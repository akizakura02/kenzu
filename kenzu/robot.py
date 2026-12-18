"""関節つきの多部品モデルを、シミュレーション用の URDF と MJCF（MuJoCo）に書き出す。

プロジェクトで `project.robot = RobotSpec(...)` を定義し、

  python -m kenzu urdf <project.py> [-o 出力フォルダ]

で次を出力する（単位はメートル・kg・ラジアン）。

  meshes/<部品>.stl   部品ごとの見た目用メッシュ（部品の座標のまま。リンクへの置き方は URDF/MJCF 側）
  <name>.urdf         URDF（見た目 = 部品メッシュ、衝突 = 単純形状、質量・慣性 = 部品の形と質量から計算）
  <name>.xml          MJCF（同じ内容 + 関節の慣性・摩擦・位置サーボ・IMU・カメラ・立ち姿勢のキーフレーム）
  scene.xml           床と照明つきの MuJoCo シーン
  check.json          検証の結果（URDF の順運動学と kenzu の配置の一致、質量、MuJoCo で立てたときの結果）

リンクの質量・重心・慣性テンソルは、そのリンクに属する全インスタンス（印刷品・購入品・質量だけの点）を
「形の中で密度が一様」として足し合わせて求める（平行軸の定理）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh

from .assembly import T, apply
from .geom import as_shape, to_mesh


# ------------------------------------------------------------
# 仕様
# ------------------------------------------------------------
@dataclass
class Joint:
    name: str
    parent: str
    child: str
    xyz_mm: tuple                      # 親リンクの座標での関節の位置（全関節 0 のとき。回転はなし）
    axis: tuple = (0.0, 0.0, 1.0)
    type: str = "revolute"             # revolute / fixed
    lower: float = 0.0                 # rad
    upper: float = 0.0                 # rad
    effort: float = 1.0                # N·m（URDF の limit）
    velocity: float = 1.0              # rad/s（URDF の limit）
    damping: float = 0.0               # N·m·s/rad
    friction: float = 0.0              # N·m（URDF の dynamics friction / MJCF の frictionloss）
    armature: float = 0.0              # kg·m²（減速機の反映慣性。MJCF のみ）
    kp: float = 0.0                    # 位置サーボの比例ゲイン N·m/rad（MJCF。0 ならアクチュエータなし）
    kv: float = 0.0                    # 位置サーボの速度ゲイン N·m·s/rad
    dont_collapse: bool = False        # 固定関節を Isaac Gym/Lab で消さない（足先リンク用）
    mimic: tuple | None = None         # (相手の関節名, 倍率)。相手に連動する関節（平行リンクのクランク・ロッドなど）


@dataclass
class Collision:
    link: str
    type: str                          # box / sphere / cylinder
    size_mm: tuple                     # box: 全長 (x, y, z) / sphere: (r,) / cylinder: (r, 長さ)
    xyz_mm: tuple = (0.0, 0.0, 0.0)    # リンク座標での中心
    name: str = ""
    friction: float | None = None      # MJCF の摩擦係数（足先など）


@dataclass
class Site:
    name: str
    link: str
    xyz_mm: tuple
    kind: str = "site"                 # site / camera
    xyaxes: tuple | None = None        # camera の向き（MJCF）
    fovy: float | None = None


@dataclass
class RobotSpec:
    name: str
    base: str
    joints: list
    link_of: Callable                  # Inst -> リンク名（None なら含めない）
    zero_pose: dict                    # 全関節 0 のときの layout の姿勢
    collisions: Callable               # p -> [Collision]
    pose_from_q: Callable | None = None    # {関節名: rad} -> layout の姿勢（検証用）
    home_q: dict | None = None             # 立ち姿勢 {関節名: rad}
    sites: Callable | None = None          # p -> [Site]
    imu_site: str | None = None
    foot_links: list = field(default_factory=list)
    timestep: float = 0.002
    readme_extra: str = ""                 # README の後半に足す説明（Markdown）
    extra_files: list = field(default_factory=list)   # 出力フォルダへ一緒にコピーするファイル
    visual: Callable | None = None         # Inst -> bool。False の部品は質量だけ数えて、見た目には出さない（ねじなど）


# ------------------------------------------------------------
# 小道具
# ------------------------------------------------------------
def _f(x, n=6):
    s = f"{x:.{n}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _v(xs, n=6):
    return " ".join(_f(x, n) for x in xs)


def _rpy(R):
    """URDF の rpy（固定軸 X→Y→Z：R = Rz(y) Ry(p) Rx(r)）"""
    sy = -R[2, 0]
    if abs(sy) < 1 - 1e-9:
        pitch = math.asin(sy)
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:                                   # ジンバルロック
        pitch = math.copysign(math.pi / 2, sy)
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


def _quat(R):
    """MJCF の quat（w x y z）"""
    q = trimesh.transformations.quaternion_from_matrix(np.vstack([np.hstack([R, [[0], [0], [0]]]), [0, 0, 0, 1]]))
    return q if q[0] >= 0 else -q


def _hex_rgba(c, a=1.0):
    c = c.lstrip("#")
    return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [a]


def _rot_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _axis_rot(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    R = np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K
    M = np.eye(4)
    M[:3, :3] = R
    return M


def _ordered(spec):
    """親が先に来る順に関節を並べる。"""
    known, out, rest = {spec.base}, [], list(spec.joints)
    while rest:
        nxt = [j for j in rest if j.parent in known]
        if not nxt:
            raise ValueError("関節の親子がつながっていません: " + ", ".join(j.name for j in rest))
        for j in nxt:
            out.append(j)
            known.add(j.child)
            rest.remove(j)
    return out


def _part_mass_g(d, shape):
    from .project import part_mass_g
    return part_mass_g(d, shape)


def _mass_props(mesh_mm, M_mm, mass_kg):
    """部品のメッシュ（mm）をリンク座標に置き、一様密度で質量 mass_kg にしたときの (重心 m, 重心まわりの慣性 kg·m²)。"""
    m = mesh_mm.copy()
    m.apply_transform(M_mm)
    m.apply_scale(0.001)
    if m.is_watertight and m.volume > 1e-12:
        m.density = mass_kg / m.volume
        return np.asarray(m.center_mass), np.asarray(m.moment_inertia)
    # 閉じていない形は外接箱で近似
    lo, hi = m.bounds
    s = hi - lo
    I = mass_kg / 12 * np.diag([s[1] ** 2 + s[2] ** 2, s[0] ** 2 + s[2] ** 2, s[0] ** 2 + s[1] ** 2])
    return (lo + hi) / 2, I


def _combine(items):
    """[(質量, 重心, 重心まわりの慣性)] → 合計。"""
    M = sum(m for m, _, _ in items)
    if M <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))
    C = sum(m * c for m, c, _ in items) / M
    I = np.zeros((3, 3))
    for m, c, Ii in items:
        d = c - C
        I += Ii + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return M, C, I


# ------------------------------------------------------------
# 書き出し
# ------------------------------------------------------------
def build_model(prj):
    """リンクごとの部品配置・質量特性・衝突形状を計算する（書き出しと検証の共通部分）。"""
    spec, p = prj.robot, prj.p
    shapes = {n: as_shape(d.fn(p)) for n, d in prj.parts.items()}
    joints = _ordered(spec)
    frames = {spec.base: np.eye(4)}
    for j in joints:
        frames[j.child] = frames[j.parent] @ T(*j.xyz_mm)
    links = {name: {"visuals": [], "items": [], "mass_parts": []} for name in frames}
    insts = prj.layout_fn(p, spec.zero_pose)
    mass_mesh = {}
    vis_parts = set()
    for i in insts:
        if i.part not in shapes:
            continue
        link = spec.link_of(i)
        if link is None:
            continue
        if link not in links:
            raise ValueError(f"インスタンス {i.name} のリンク {link} が関節の定義にありません")
        d = prj.parts[i.part]
        Mloc = np.linalg.inv(frames[link]) @ i.M
        if d.kind in ("printed", "purchased") and (spec.visual is None or spec.visual(i)):
            links[link]["visuals"].append((i.name, i.part, Mloc))
            vis_parts.add(i.part)
        mg = _part_mass_g(d, shapes[i.part])
        if mg > 0:
            if i.part not in mass_mesh:
                mass_mesh[i.part] = to_mesh(shapes[i.part], tol=0.05, ang=0.2)
            c, I = _mass_props(mass_mesh[i.part], Mloc, mg / 1000.0)
            links[link]["items"].append((mg / 1000.0, c, I))
            links[link]["mass_parts"].append((i.name, round(mg, 1)))
    for name, L in links.items():
        L["mass"], L["com"], L["inertia"] = _combine(L["items"])
    cols = {}
    for c in spec.collisions(p):
        cols.setdefault(c.link, []).append(c)
    sites = spec.sites(p) if spec.sites else []
    return dict(spec=spec, joints=joints, frames=frames, links=links, shapes=shapes, vis_parts=sorted(vis_parts),
                cols=cols, sites=sites)


def _inertia_ok(I, m):
    if m <= 0:
        return False
    w = np.linalg.eigvalsh(I)
    return bool(w.min() > 0 and w[0] + w[1] >= w[2] * (1 - 1e-6))


def write_urdf(model, path, mesh_dir="meshes"):
    spec, prj_parts = model["spec"], model["prj_parts"]
    L = []
    L.append('<?xml version="1.0" encoding="utf-8"?>')
    L.append(f'<!-- kenzu で生成: {spec.name}。単位 m・kg・rad。関節の向きと可動範囲は README を参照 -->')
    L.append(f'<robot name="{spec.name}">')
    for part in model["vis_parts"]:
        r = _hex_rgba(prj_parts[part].color)
        L.append(f'  <material name="{part}"><color rgba="{_v(r, 3)}"/></material>')
    order = [spec.base] + [j.child for j in _dfs_all(model)]
    for link in order:
        D = model["links"][link]
        L.append(f'  <link name="{link}">')
        m, c, I = D["mass"], D["com"], D["inertia"]
        if m > 0:
            L.append("    <inertial>")
            L.append(f'      <origin xyz="{_v(c)}" rpy="0 0 0"/>')
            L.append(f'      <mass value="{_f(m, 5)}"/>')
            L.append(f'      <inertia ixx="{I[0, 0]:.4e}" ixy="{I[0, 1]:.4e}" ixz="{I[0, 2]:.4e}" '
                     f'iyy="{I[1, 1]:.4e}" iyz="{I[1, 2]:.4e}" izz="{I[2, 2]:.4e}"/>')
            L.append("    </inertial>")
        for (iname, part, M) in D["visuals"]:
            xyz = M[:3, 3] / 1000.0
            rpy = _rpy(M[:3, :3])
            L.append(f'    <visual name="{iname}">')
            L.append(f'      <origin xyz="{_v(xyz)}" rpy="{_v(rpy)}"/>')
            L.append(f'      <geometry><mesh filename="{mesh_dir}/{part}.stl"/></geometry>')
            L.append(f'      <material name="{part}"/>')
            L.append("    </visual>")
        for k, cg in enumerate(model["cols"].get(link, [])):
            xyz = np.asarray(cg.xyz_mm) / 1000.0
            if cg.type == "box":
                geo = f'<box size="{_v(np.asarray(cg.size_mm) / 1000.0)}"/>'
            elif cg.type == "sphere":
                geo = f'<sphere radius="{_f(cg.size_mm[0] / 1000.0)}"/>'
            else:
                geo = f'<cylinder radius="{_f(cg.size_mm[0] / 1000.0)}" length="{_f(cg.size_mm[1] / 1000.0)}"/>'
            L.append(f'    <collision name="{cg.name or f"{link}_col{k}"}">')
            L.append(f'      <origin xyz="{_v(xyz)}" rpy="0 0 0"/>')
            L.append(f"      <geometry>{geo}</geometry>")
            L.append("    </collision>")
        L.append("  </link>")
    for j in _dfs_all(model):
        extra = ' dont_collapse="true"' if j.dont_collapse else ""
        L.append(f'  <joint name="{j.name}" type="{j.type}"{extra}>')
        L.append(f'    <origin xyz="{_v(np.asarray(j.xyz_mm) / 1000.0)}" rpy="0 0 0"/>')
        L.append(f'    <parent link="{j.parent}"/>')
        L.append(f'    <child link="{j.child}"/>')
        if j.type != "fixed":
            L.append(f'    <axis xyz="{_v(j.axis)}"/>')
            L.append(f'    <limit lower="{_f(j.lower)}" upper="{_f(j.upper)}" effort="{_f(j.effort)}" velocity="{_f(j.velocity)}"/>')
            L.append(f'    <dynamics damping="{_f(j.damping)}" friction="{_f(j.friction)}"/>')
            if j.mimic:
                L.append(f'    <mimic joint="{j.mimic[0]}" multiplier="{_f(j.mimic[1])}" offset="0"/>')
        L.append("  </joint>")
    L.append("</robot>")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def write_mjcf(model, path, home_height_m, mesh_dir="meshes"):
    spec, prj_parts = model["spec"], model["prj_parts"]
    joints = model["joints"]
    by_child = {j.child: j for j in joints}
    kids = {}
    for j in joints:
        kids.setdefault(j.parent, []).append(j)
    act = [j for j in _dfs_joints(model) if j.kp > 0]          # 脚ごとに 股→太もも→すね の順（Unitree の MJCF と同じ）
    L = []
    L.append(f'<mujoco model="{spec.name}">')
    L.append(f'  <!-- kenzu で生成。単位 m・kg・rad。サーボの値（kp/kv/armature/摩擦）は実機で同定するまでの目安 -->')
    L.append(f'  <compiler angle="radian" meshdir="{mesh_dir}" autolimits="true"/>')
    L.append(f'  <option timestep="{_f(spec.timestep)}" integrator="implicitfast"/>')
    L.append("  <default>")
    L.append(f'    <default class="{spec.name}">')
    L.append('      <geom contype="0" conaffinity="0"/>')
    L.append('      <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" density="0"/></default>')
    L.append('      <default class="collision"><geom group="3" contype="1" conaffinity="1" density="0" friction="0.8 0.02 0.01"/></default>')
    L.append("    </default>")
    L.append("  </default>")
    L.append("  <asset>")
    for part in model["vis_parts"]:
        r = _hex_rgba(prj_parts[part].color)
        L.append(f'    <material name="{part}" rgba="{_v(r, 3)}"/>')
    for part in model["vis_parts"]:
        L.append(f'    <mesh name="{part}" file="{part}.stl"/>')
    L.append("  </asset>")
    L.append("  <worldbody>")
    site_by_link = {}
    for s in model["sites"]:
        site_by_link.setdefault(s.link, []).append(s)

    def body(link, indent, pos_m, is_root=False):
        D = model["links"][link]
        pad = " " * indent
        attrs = f'name="{link}" pos="{_v(pos_m)}"'
        if is_root:
            attrs += f' childclass="{spec.name}"'
        L.append(f"{pad}<body {attrs}>")
        if is_root:
            L.append(f'{pad}  <freejoint name="root"/>')
        m, c, I = D["mass"], D["com"], D["inertia"]
        if m > 0:
            L.append(f'{pad}  <inertial pos="{_v(c)}" mass="{_f(m, 5)}" fullinertia="{I[0, 0]:.4e} {I[1, 1]:.4e} {I[2, 2]:.4e} {I[0, 1]:.4e} {I[0, 2]:.4e} {I[1, 2]:.4e}"/>')
        j = by_child.get(link)
        if j is not None and j.type != "fixed":
            L.append(f'{pad}  <joint name="{j.name}" axis="{_v(j.axis)}" range="{_f(j.lower)} {_f(j.upper)}" '
                     f'armature="{_f(j.armature)}" damping="{_f(j.damping)}" frictionloss="{_f(j.friction)}"/>')
        for (iname, part, M) in D["visuals"]:
            q = _quat(M[:3, :3])
            L.append(f'{pad}  <geom class="visual" name="{iname}" mesh="{part}" material="{part}" pos="{_v(M[:3, 3] / 1000.0)}" quat="{_v(q)}"/>')
        for k, cg in enumerate(model["cols"].get(link, [])):
            xyz = np.asarray(cg.xyz_mm) / 1000.0
            fr = f' friction="{_f(cg.friction)} 0.02 0.01"' if cg.friction is not None else ""
            nm = cg.name or f"{link}_col{k}"
            if cg.type == "box":
                L.append(f'{pad}  <geom class="collision" name="{nm}" type="box" size="{_v(np.asarray(cg.size_mm) / 2000.0)}" pos="{_v(xyz)}"{fr}/>')
            elif cg.type == "sphere":
                L.append(f'{pad}  <geom class="collision" name="{nm}" type="sphere" size="{_f(cg.size_mm[0] / 1000.0)}" pos="{_v(xyz)}"{fr}/>')
            else:
                L.append(f'{pad}  <geom class="collision" name="{nm}" type="cylinder" size="{_f(cg.size_mm[0] / 1000.0)} {_f(cg.size_mm[1] / 2000.0)}" pos="{_v(xyz)}"{fr}/>')
        for s in site_by_link.get(link, []):
            xyz = np.asarray(s.xyz_mm) / 1000.0
            if s.kind == "camera":
                L.append(f'{pad}  <camera name="{s.name}" pos="{_v(xyz)}" xyaxes="{_v(s.xyaxes)}" fovy="{_f(s.fovy or 45)}"/>')
            else:
                L.append(f'{pad}  <site name="{s.name}" pos="{_v(xyz)}" size="0.005"/>')
        for cj in kids.get(link, []):
            body(cj.child, indent + 2, np.asarray(cj.xyz_mm) / 1000.0)
        L.append(f"{pad}</body>")

    body(spec.base, 4, [0, 0, home_height_m], is_root=True)
    L.append("  </worldbody>")
    if act:
        L.append("  <actuator>")
        for j in act:
            L.append(f'    <position name="{j.name.replace("_joint", "")}" joint="{j.name}" kp="{_f(j.kp)}" kv="{_f(j.kv)}" '
                     f'inheritrange="1" forcerange="{_f(-j.effort)} {_f(j.effort)}"/>')
        L.append("  </actuator>")
    mim = [j for j in _dfs_joints(model) if j.mimic]
    if mim:                                                    # 連動する関節
        L.append("  <equality>")
        for j in mim:
            L.append(f'    <joint joint1="{j.name}" joint2="{j.mimic[0]}" polycoef="0 {_f(j.mimic[1])} 0 0 0" solref="0.004 1" solimp="0.95 0.99 0.001"/>')
        L.append("  </equality>")
    if spec.imu_site:
        s = spec.imu_site
        L.append("  <sensor>")
        L.append(f'    <framequat name="imu_quat" objtype="site" objname="{s}"/>')
        L.append(f'    <gyro name="imu_gyro" site="{s}"/>')
        L.append(f'    <accelerometer name="imu_acc" site="{s}"/>')
        L.append("  </sensor>")
    if spec.home_q:
        qj = [_q_of(spec.home_q, j) for j in _dfs_joints(model)]
        qpos = [0, 0, home_height_m, 1, 0, 0, 0] + qj
        ctrl = [spec.home_q.get(j.name, 0.0) for j in act]
        L.append("  <keyframe>")
        L.append(f'    <key name="home" qpos="{_v(qpos)}" ctrl="{_v(ctrl)}"/>')
        L.append("  </keyframe>")
    L.append("</mujoco>")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def _q_of(q, j):
    """関節の値。連動する関節は相手の値から計算する"""
    return j.mimic[1] * q.get(j.mimic[0], 0.0) if j.mimic else q.get(j.name, 0.0)


def _dfs_all(model):
    """木を深さ優先でたどった順の全関節（固定も含む）。脚ごとにまとまる。"""
    spec = model["spec"]
    kids = {}
    for j in model["joints"]:
        kids.setdefault(j.parent, []).append(j)
    out = []

    def go(link):
        for j in kids.get(link, []):
            out.append(j)
            go(j.child)
    go(spec.base)
    return out


def _dfs_joints(model):
    """MJCF の qpos に並ぶ順（木を深さ優先でたどる）の可動関節。"""
    spec = model["spec"]
    kids = {}
    for j in model["joints"]:
        kids.setdefault(j.parent, []).append(j)
    out = []

    def go(link):
        for j in kids.get(link, []):
            if j.type != "fixed":
                out.append(j)
            go(j.child)
    go(spec.base)
    return out


def write_scene(path, robot_file, name, home_h=0.15):
    big = home_h > 0.4                                          # 人くらいの大きさのロボット
    stat = f'center="0 0 {home_h:.2f}" extent="{home_h * 2.2:.2f}"' if big else 'center="0 0 0.1" extent="0.6"'
    # 大きなロボットは、平行光だけだと床に影のちらつき（縞）が出るので、影は追いかけるスポットライトで落とす
    light = ('<light pos="0 0 2" dir="0 0 -1" directional="true" castshadow="false" diffuse="0.55 0.55 0.55"/>\n'
             '    <light pos="0.5 -1.5 5" dir="-0.1 0.3 -1" cutoff="35" mode="trackcom" diffuse="0.3 0.3 0.3" specular="0 0 0"/>') if big else '<light pos="0 0 2" dir="0 0 -1" directional="true"/>'
    quality = '\n    <quality shadowsize="4096"/>' if big else ""
    Path(path).write_text(f"""<mujoco model="{name} scene">
  <include file="{robot_file}"/>
  <statistic {stat}/>
  <visual>{quality}
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="140" elevation="-25" offwidth="1600" offheight="1200"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.85 0.95" rgb2="1 1 1" width="512" height="512"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.85 0.85 0.85" rgb2="0.75 0.75 0.75"
             markrgb="0.6 0.6 0.6" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.1"/>
  </asset>
  <worldbody>
    {light}
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" contype="1" conaffinity="1" friction="1 0.02 0.01"/>
  </worldbody>
</mujoco>
""", encoding="utf-8")


def link_transforms(model, q):
    """全リンクのワールド変換（台座は原点、関節角 q）。"""
    spec = model["spec"]
    W = {spec.base: np.eye(4)}
    for j in model["joints"]:
        M = W[j.parent] @ T(*j.xyz_mm)
        if j.type != "fixed":
            M = M @ _axis_rot(j.axis, _q_of(q, j))
        W[j.child] = M
    return W


def _lowest(M, c):
    """衝突形状 c のいちばん低い点の高さ [mm]"""
    x = np.asarray(c.xyz_mm, float)
    if c.type == "sphere":
        return float(apply(M, [x])[0][2]) - c.size_mm[0]
    h = np.asarray(c.size_mm, float) / 2 if c.type == "box" else np.array([c.size_mm[0], c.size_mm[0], c.size_mm[1] / 2])
    P = [x + h * np.array([i, j, k]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    return float(apply(M, P)[:, 2].min())


def export(prj, out, log=print, verify=True):
    spec = prj.robot
    out = Path(out)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    model = build_model(prj)
    model["prj_parts"] = prj.parts
    # 部品メッシュ（m）
    for part in model["vis_parts"]:
        m = to_mesh(model["shapes"][part], tol=0.1, ang=0.3)
        m.apply_scale(0.001)
        m.export(out / "meshes" / f"{part}.stl")
    # 立ち姿勢での台座の高さ（足先リンクの最下点が z=0）
    home_h = 0.25
    if spec.home_q and spec.foot_links:
        W = link_transforms(model, spec.home_q)
        home_h = -min(_lowest(W[fl], c) for fl in spec.foot_links for c in model["cols"].get(fl, [])) / 1000.0
    model["home_height_m"] = home_h
    write_urdf(model, out / f"{spec.name}.urdf")
    write_mjcf(model, out / f"{spec.name}.xml", home_h)
    write_scene(out / "scene.xml", f"{spec.name}.xml", spec.name, home_h)
    links = {k: {"mass_kg": round(v["mass"], 5), "com_m": [round(float(x), 5) for x in v["com"]],
                 "inertia_ok": _inertia_ok(v["inertia"], v["mass"]), "parts": v["mass_parts"]}
             for k, v in model["links"].items()}
    total = sum(v["mass"] for v in model["links"].values())
    rep = {"name": spec.name, "total_mass_kg": round(total, 4), "home_base_height_m": round(home_h, 4), "links": links,
           "problems": []}
    for k, v in links.items():
        if v["mass_kg"] > 0 and not v["inertia_ok"]:
            rep["problems"].append(f"リンク {k} の慣性テンソルが物理的に不正")
    log(f"✓ URDF/MJCF を出力: リンク {len(model['links'])}、可動関節 {sum(1 for j in model['joints'] if j.type != 'fixed' and not j.mimic)}、"
        f"総質量 {total * 1000:.0f} g、立ち姿勢の台座の高さ {home_h * 1000:.1f} mm")
    if verify:
        rep["fk"] = verify_fk(prj, model, out / f"{spec.name}.urdf", log)
        rep["mujoco"] = verify_mujoco(prj, model, out, log)
        for sec in ("fk", "mujoco"):
            if rep[sec] and not rep[sec].get("ok", True):
                rep["problems"].append(f"{sec}: {rep[sec].get('summary', '')}")
    def _plain(o):
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    (out / "check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=_plain), encoding="utf-8")
    write_readme(model, rep, out / "README.md")
    for extra in spec_extra_files(prj):
        import shutil
        shutil.copy(extra, out / Path(extra).name)
    return rep


def spec_extra_files(prj):
    """プロジェクトが一緒に置きたいファイル（例: 動作確認のスクリプト）。"""
    return [Path(f) for f in getattr(prj.robot, "extra_files", []) if Path(f).exists()]


def _group_rows(items, key):
    """同じ値の行を {FL,FR,…}_xxx のようにまとめる。items: [(名前, 値の辞書)]"""
    groups = {}
    for name, val in items:
        pre, _, suf = name.partition("_")
        k = (suf,) + tuple(key(val))
        groups.setdefault(k, []).append((pre, name, val))
    out = []
    for k, rows in groups.items():
        if len(rows) > 1 and k[0]:
            label = "{" + ",".join(r[0] for r in rows) + "}_" + k[0]
        else:
            label = rows[0][1]
        out.append((label, rows[0][2]))
    return out


def write_readme(model, rep, path):
    spec = model["spec"]
    mv = [j for j in _dfs_all(model) if j.type != "fixed" and not j.mimic]
    mm = [j for j in _dfs_all(model) if j.mimic]
    L = [f"# {spec.name} — シミュレーション用モデル（URDF / MJCF）", "",
         "kenzu の設計データから `python -m kenzu urdf <project.py>` で生成しています。寸法・部品の配置・質量は設計と同じで、"
         "設計を変えたら同じコマンドで作り直せます。単位は m・kg・rad。この README の表と `check.json` は生成のたびに更新されます。", "",
         "| ファイル | 内容 |", "|---|---|",
         f"| `{spec.name}.urdf` | URDF。見た目 = 部品ごとのメッシュ、衝突 = 箱と球、質量・慣性 = 部品の形と質量から計算 |",
         f"| `{spec.name}.xml` | MuJoCo 用（MJCF）。URDF と同じ内容に、位置サーボ・関節の慣性と摩擦・センサ・キーフレーム `home` を追加 |",
         f"| `scene.xml` | 床と照明つきのシーン（`{spec.name}.xml` を読み込む） |",
         "| `meshes/` | 部品ごとの STL（メートル） |",
         "| `check.json` | 検証の結果 |", "",
         "## 関節", "",
         "| 関節 | 軸 | 範囲 [rad] | 範囲 [度] |", "|---|---|---|---|"]
    for label, j in _group_rows([(j.name, j) for j in mv], lambda j: (j.axis, round(j.lower, 6), round(j.upper, 6))):
        ax = {(1, 0, 0): "+x", (0, 1, 0): "+y", (0, 0, 1): "+z", (-1, 0, 0): "−x", (0, -1, 0): "−y", (0, 0, -1): "−z"}.get(
            tuple(int(round(a)) for a in j.axis), _v(j.axis, 3))
        L.append(f"| `{label}` | {ax} | {j.lower:+.3f} 〜 {j.upper:+.3f} | {math.degrees(j.lower):+.0f} 〜 {math.degrees(j.upper):+.0f} |")
    if mm:
        L += ["", "連動する関節（駆動はしない。URDF は `<mimic>`、MJCF は `<equality>` で表す）: " + "、".join(f"`{j.name}` = {_f(j.mimic[1])} × `{j.mimic[0]}`" for j in mm)]
    if spec.home_q:
        L += ["", f"立ち姿勢（キーフレーム `home`）。台座の原点は床から {model['home_height_m']:.3f} m:", "",
              "| 関節 | 値 [rad] | [度] |", "|---|---|---|"]
        for label, v in _group_rows([(j.name, spec.home_q.get(j.name, 0.0)) for j in mv], lambda v: (round(v, 4),)):
            L.append(f"| `{label}` | {v:+.4f} | {math.degrees(v):+.1f} |")
    L += ["", f"## 質量（合計 {rep['total_mass_kg']:.3f} kg）", "", "| リンク | 質量 [g] | 重心 [m]（リンク座標。まとめた行は最初のリンクの値。左右・前後は鏡像） |", "|---|---|---|"]
    order = [spec.base] + [j.child for j in _dfs_all(model)]
    items = [(n, model["links"][n]) for n in order]
    for label, D in _group_rows(items, lambda D: (round(D["mass"], 6),)):
        L.append(f"| `{label}` | {D['mass'] * 1000:.1f} | ({_v(D['com'], 4)}) |")
    L += ["", "## 関節の駆動（URDF の limit/dynamics と MJCF の値）", "",
          "| 関節 | 最大トルク N·m | 最大速度 rad/s | kp N·m/rad | kv N·m·s/rad | armature kg·m² | damping | 摩擦 N·m |",
          "|---|---|---|---|---|---|---|---|"]
    for label, j in _group_rows([(j.name, j) for j in mv], lambda j: (j.effort, j.velocity, j.kp, j.kv, j.armature, j.damping, j.friction)):
        L.append(f"| `{label}` | {j.effort:.2f} | {j.velocity:.2f} | {_f(j.kp)} | {_f(j.kv)} | {_f(j.armature)} | {_f(j.damping)} | {_f(j.friction)} |")
    L += ["", "## 検証の結果", ""]
    for sec in ("fk", "mujoco"):
        r = rep.get(sec) or {}
        if r.get("summary"):
            L.append(f"- {'合格' if r.get('ok', True) else '要確認'}: {r['summary']}")
    if rep.get("problems"):
        L += [f"- 問題: {x}" for x in rep["problems"]]
    if spec.readme_extra:
        L += ["", spec.readme_extra.strip()]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------
# 検証
# ------------------------------------------------------------
def verify_fk(prj, model, urdf_path, log=print, n=25, seed=1):
    """URDF を別の実装（yourdfpy）で読み、ランダムな関節角で
    各部品の位置・向きが kenzu の配置（layout）と一致するかを確かめる。"""
    spec = model["spec"]
    try:
        import yourdfpy
    except Exception:
        log("  （yourdfpy が無いので URDF の順運動学の照合は省略: pip install yourdfpy）")
        return {"ok": True, "skipped": True}
    robot = yourdfpy.URDF.load(str(urdf_path), build_scene_graph=True, load_meshes=False)
    movable = [j for j in model["joints"] if j.type != "fixed" and not j.mimic]
    rng = np.random.default_rng(seed)
    worst_mm, worst_deg = 0.0, 0.0
    checked = 0
    for k in range(n):
        q = {j.name: float(rng.uniform(j.lower, j.upper)) if k else 0.0 for j in movable}
        robot.update_cfg(q)
        pose = spec.pose_from_q(q)
        ref = {i.name: i for i in prj.layout_fn(prj.p, pose)}
        for link, D in model["links"].items():
            Tl = robot.get_transform(frame_to=link, frame_from=robot.base_link)
            for (iname, part, Mloc) in D["visuals"]:
                Mm = Mloc.copy()
                Mm[:3, 3] /= 1000.0
                got = Tl @ Mm
                want = ref[iname].M.copy()
                want[:3, 3] /= 1000.0
                dp = float(np.linalg.norm(got[:3, 3] - want[:3, 3])) * 1000
                dR = got[:3, :3].T @ want[:3, :3]
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2))))
                worst_mm, worst_deg = max(worst_mm, dp), max(worst_deg, ang)
                checked += 1
    ok = worst_mm < 0.01 and worst_deg < 0.01
    s = f"{n} 通りの関節角 × 部品 {checked // n} 個で、URDF の順運動学と kenzu の配置の差は最大 {worst_mm:.2e} mm / {worst_deg:.2e}°"
    log(f"{'✓' if ok else '✗'} {s}")
    return {"ok": ok, "summary": s, "max_mm": worst_mm, "max_deg": worst_deg}


def verify_mujoco(prj, model, out, log=print, seconds=3.0):
    """MuJoCo で読み込み、立ち姿勢を保てるか・関節トルク・台座の高さを確かめる。"""
    spec = model["spec"]
    try:
        import mujoco
    except Exception:
        log("  （mujoco が無いので MuJoCo での確認は省略: pip install mujoco）")
        return {"ok": True, "skipped": True}
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    d = mujoco.MjData(m)
    total = float(sum(m.body_mass))
    res = {"mujoco_version": mujoco.__version__, "nbody": int(m.nbody), "njnt": int(m.njnt), "nu": int(m.nu),
           "total_mass_kg": round(total, 4)}
    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key < 0 or not spec.home_q:
        res.update(ok=True, summary="キーフレームが無いので立ち姿勢の確認は省略")
        return res
    mujoco.mj_resetDataKeyframe(m, d, key)
    d.qpos[2] += 0.01                                 # 1cm 上から落とす
    steps = int(seconds / m.opt.timestep)
    hz, roll_pitch, forces = [], [], []
    for k in range(steps):
        mujoco.mj_step(m, d)
        if k % 10 == 0:
            hz.append(float(d.qpos[2]))
            w, x, y, z = d.qpos[3:7]
            roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
            pitch = math.degrees(math.asin(max(-1, min(1, 2 * (w * y - z * x)))))
            roll_pitch.append((roll, pitch))
            forces.append(np.abs(d.actuator_force).copy())
    h_end = hz[-1]
    rp = np.abs(np.array(roll_pitch[len(roll_pitch) // 2:])).max(axis=0)
    F = np.array(forces[len(forces) // 2:])
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    mean_force = F.mean(axis=0)
    eff = np.array([abs(m.actuator_forcerange[i, 1]) for i in range(m.nu)])
    per_kind = {}
    for nme, f in zip(names, mean_force):
        kind = nme.split("_", 1)[1] if "_" in nme else nme
        per_kind[kind] = max(per_kind.get(kind, 0.0), float(f))
    ok = bool(abs(h_end - model["home_height_m"]) < 0.012 and rp.max() < 3.0 and (F.max(axis=0) < eff * 0.999).all())
    s = (f"立ち姿勢を {seconds:.0f} 秒保持: 台座の高さ {h_end * 1000:.1f} mm（設計 {model['home_height_m'] * 1000:.1f} mm）、"
         f"傾き 最大 roll {rp[0]:.2f}° / pitch {rp[1]:.2f}°、関節トルク（平均の最大）" +
         " / ".join(f"{k} {v:.2f} N·m" for k, v in per_kind.items()))
    log(f"{'✓' if ok else '✗'} MuJoCo {mujoco.__version__}: 総質量 {total * 1000:.0f} g。{s}")
    res.update(ok=ok, summary=s, base_height_m=h_end, max_roll_pitch_deg=[float(x) for x in rp],
               mean_torque_by_joint=per_kind, height_trace_m=hz[::5])
    return res


def render_mujoco(out_dir, scene, images, size=(960, 640)):
    """MuJoCo の画面をオフスクリーンで画像に（EGL が必要）。images: [(ファイル名, qpos 上書き dict or None, カメラ設定)]"""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    from PIL import Image
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, size[1], size[0])
    paths = []
    for fname, setup, cam in images:
        mujoco.mj_resetDataKeyframe(m, d, 0)
        if setup:
            setup(m, d)
        mujoco.mj_forward(m, d)
        c = mujoco.MjvCamera()
        c.type = mujoco.mjtCamera.mjCAMERA_FREE
        c.lookat[:] = cam.get("lookat", (0, 0, 0.1))
        c.distance, c.azimuth, c.elevation = cam.get("distance", 0.7), cam.get("azimuth", 140), cam.get("elevation", -20)
        r.update_scene(d, camera=c)
        img = r.render()
        Image.fromarray(img).save(out_dir / fname)
        paths.append(out_dir / fname)
    r.close()
    return paths
