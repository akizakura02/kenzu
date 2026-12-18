"""シミュレーション用（URDF / MJCF）:  python -m kenzu urdf projects/humanoid/project.py

関節・リンクの名前と並びは Unitree G1 の公開モデルに合わせてある（left_hip_pitch_joint など）。
全関節 0 で直立・腕は真下。リンクの座標軸は全関節 0 のとき骨盤と同じ向き（x 前・y 左・z 上）。
"""
from pathlib import Path

from .base import *                     # noqa: F401,F403
from .base import math, np
from kenzu.robot import Collision, Joint, RobotSpec, Site
from .arm import GR_A
from .body import A as POSES, LIMITS
from .checks import JOINT_MOTOR
from .hw import MOT
from .leg import ank_ysf
from .torso import IMU_X, z_base, z_top
from .head import CAM_X

SIDE = {"L": "left", "R": "right"}
# 関節ごとの駆動の値: kp [N·m/rad], kv [N·m·s/rad]（位置サーボの目安。実機の MIT モードの Kp/Kd の初期値にもなる）
GAIN = {"hip_pitch": (400, 10.0), "hip_roll": (400, 10.0), "hip_yaw": (200, 5.0), "knee": (500, 12.0), "ankle_pitch": (400, 8.0), "ankle_roll": (200, 3.0), "waist": (300, 8.0),
        "sh_pitch": (120, 3.0), "sh_roll": (120, 3.0), "sh_yaw": (60, 1.5), "elbow": (80, 1.5), "wrist": (20, 0.4)}
FRIC = {"RS04": (0.8, 0.10), "RS03": (0.5, 0.06), "RS06": (0.25, 0.03), "RS02": (0.15, 0.02), "RS05": (0.08, 0.01)}      # (静摩擦 N·m, 粘性 N·m·s/rad)。推定
STS = dict(effort=30 * 0.0981, velocity=math.radians(60) / 0.222, damping=0.1, friction=0.1, armature=0.003, kp=10.0, kv=0.2)


def motor_kw(j):
    m = MOT[JOINT_MOTOR[j]]
    fr, dp = FRIC[m.key]
    return dict(effort=float(m.peak), velocity=m.rpm0 * math.pi / 30, armature=m.J, friction=fr, damping=dp, kp=float(GAIN[j][0]), kv=float(GAIN[j][1]))


def lim(j, side="L"):
    lo, hi = LIMITS[j]
    if side == "R" and j in ("hip_roll", "hip_yaw", "ankle_roll", "sh_roll", "sh_yaw", "wrist"):
        lo, hi = -hi, -lo
    return dict(lower=math.radians(lo), upper=math.radians(hi))


X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def _joints(p):
    J = []
    zt = z_base(p)[0]
    for s, n in SIDE.items():
        k = 1 if s == "L" else -1
        chain = [("hip_pitch", "pelvis", (0, k * p.hip_y, 0), Y), ("hip_roll", None, (0, 0, 0), X), ("hip_yaw", None, (0, 0, 0), Z), ("knee", None, (0, 0, -p.L_thigh), Y),
                 ("ankle_pitch", None, (0, 0, -p.L_shank), Y), ("ankle_roll", None, (0, 0, -p.ank_d), X)]
        par = "pelvis"
        for j, _, xyz, ax in chain:
            J.append(Joint(f"{n}_{j}_joint", par, f"{n}_{j}_link", xyz, ax, **lim(j, s), **motor_kw(j)))
            par = f"{n}_{j}_link"
        y0 = ank_ysf(p) + MOT["RS03"].fz
        r = LIMITS["ankle_pitch"]
        rr = dict(lower=math.radians(r[0]) - 0.1, upper=math.radians(r[1]) + 0.1)
        J.append(Joint(f"{n}_ankle_crank_joint", f"{n}_knee_link", f"{n}_ankle_crank_link", (0, k * y0, -p.ankm_z), Y, **rr, effort=60.0, velocity=20.0, mimic=(f"{n}_ankle_pitch_joint", 1.0)))
        J.append(Joint(f"{n}_ankle_rod_joint", f"{n}_ankle_crank_link", f"{n}_ankle_rod_link", (p.crank, k * (p.rod_y - y0), 0), Y, lower=-rr["upper"], upper=-rr["lower"], effort=1.0, velocity=20.0, mimic=(f"{n}_ankle_pitch_joint", -1.0)))
    J.append(Joint("waist_yaw_joint", "pelvis", "torso_link", (0, 0, zt), Z, **lim("waist"), **motor_kw("waist")))
    for s, n in SIDE.items():
        k = 1 if s == "L" else -1
        chain = [("shoulder_pitch", "sh_pitch", (0, k * p.arm_y, p.sh_z - zt), Y), ("shoulder_roll", "sh_roll", (0, 0, 0), X), ("shoulder_yaw", "sh_yaw", (0, 0, 0), Z),
                 ("elbow", "elbow", (0, 0, -p.L_uarm), Y), ("wrist_roll", "wrist", (0, 0, -p.L_farm), Z)]
        par = "torso_link"
        for nm, j, xyz, ax in chain:
            J.append(Joint(f"{n}_{nm}_joint", par, f"{n}_{nm}_link", xyz, ax, **lim(j, s), **motor_kw(j)))
            par = f"{n}_{nm}_link"
        J.append(Joint(f"{n}_gripper_joint", par, f"{n}_gripper_link", (0, 0, GR_A), (0, -1, 0), **lim("grip"), **STS))
    J.append(Joint("neck_yaw_joint", "torso_link", "neck_yaw_link", (p.neck_x, 0, z_top(p)[1] - zt), Z, **lim("neck_yaw"), **STS))
    J.append(Joint("neck_pitch_joint", "neck_yaw_link", "head_link", (0, 0, p.neck_h), Y, **lim("neck_pitch"), **STS))
    return J


LEG_LINK = {"0": "pelvis", "1": "hip_pitch_link", "2": "hip_roll_link", "3": "hip_yaw_link", "4": "knee_link", "5": "ankle_pitch_link", "6": "ankle_roll_link",
            "crank": "ankle_crank_link", "rod": "ankle_rod_link", "a0": "torso_link", "a1": "shoulder_pitch_link", "a2": "shoulder_roll_link", "a3": "shoulder_yaw_link",
            "a4": "elbow_link", "a5": "wrist_roll_link", "a6": "gripper_link"}


def _link_of(inst):
    g = inst.group
    one = {"base": "pelvis", "torso": "torso_link", "neck": "neck_yaw_link", "head": "head_link"}
    if g in one:
        return one[g]
    k = LEG_LINK[g[1:]]
    return k if k in ("pelvis", "torso_link") else f"{SIDE[g[0]]}_{k}"


def _box(link, x0, x1, y0, y1, z0, z1, name="", **k):
    return Collision(link, "box", (x1 - x0, y1 - y0, z1 - z0), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), name, **k)


def _collisions(p):
    """衝突形状（箱と円柱）。リンク座標・全関節 0 のとき"""
    zt = z_base(p)[0]
    C = [_box("pelvis", -66, 66, -62, 62, -58, 69, "pelvis_col"), Collision("pelvis", "cylinder", (57.0, 70.0), (0, 0, 104.0), "waist_col"),
         _box("torso_link", -84, 104, -91, 91, 2, 396, "torso_col"), _box("torso_link", -66, 66, -119, 119, 283, 380, "shoulder_col"),
         _box("head_link", -74, 79, -71, 71, 14, 181, "head_col")]
    for s, n in SIDE.items():
        k = 1 if s == "L" else -1

        def ys(a, b):
            return tuple(sorted((k * a, k * b)))
        C += [Collision(f"{n}_hip_yaw_link", "cylinder", (57.0, 190.0), (0, 0, -185.0), f"{n}_thigh_col"),
              _box(f"{n}_hip_yaw_link", -57, 57, *ys(-42, 48), -p.L_thigh - 57, -p.L_thigh + 70, f"{n}_knee_col"),
              _box(f"{n}_knee_link", -56, 56, *ys(-27, 48), -240, -80, f"{n}_shank_col"), _box(f"{n}_knee_link", -32, 32, -29, 29, -p.L_shank + 25, -240, f"{n}_shin_col"),
              _box(f"{n}_ankle_roll_link", -64, 138, -43, 43, -p.ank_h, -p.ank_h + 14, f"{n}_foot_col", friction=0.9),
              Collision(f"{n}_shoulder_roll_link", "cylinder", (44.0, 90.0), (0, 0, -8.0), f"{n}_shoulder_roll_col"),
              Collision(f"{n}_shoulder_yaw_link", "cylinder", (45.0, 180.0), (0, 0, -160.0), f"{n}_upper_arm_col"),
              Collision(f"{n}_elbow_link", "cylinder", (29.0, 165.0), (0, 0, -130.0), f"{n}_forearm_col"),
              _box(f"{n}_wrist_roll_link", -24, 18, -24, 24, -138, -6, f"{n}_hand_col")]
    return C


def _sites(p):
    zt = z_base(p)
    S = [Site("imu", "torso_link", (IMU_X, 0, zt[0] + 7.1 + 3.0 - zt[0])),
         Site("head_camera", "head_link", (CAM_X, 17.5, p.cam_z), kind="camera", xyaxes=(0, -1, 0, 0, 0, 1), fovy=42.0)]
    for s, n in SIDE.items():
        S += [Site(f"{n}_foot_site", f"{n}_ankle_roll_link", (0, 0, -p.ank_h)), Site(f"{n}_hand_site", f"{n}_wrist_roll_link", (-12.0, 0, -117.0))]
    return S


NAMES_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
NAMES_ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "gripper")


def pose_from_q(q):
    """URDF の関節角 [rad] → 設計の姿勢 [度]"""
    d = lambda n: math.degrees(q.get(n + "_joint", 0.0))
    out = {"W": d("waist_yaw"), "H": (d("neck_yaw"), d("neck_pitch"))}
    for s, n in SIDE.items():
        out[s + "L"] = tuple(d(f"{n}_{j}") for j in NAMES_LEG)
        out[s + "A"] = tuple(d(f"{n}_{j}") for j in NAMES_ARM)
    return out


def q_from_pose(pose):
    """設計の姿勢 [度] → URDF の関節角 [rad]"""
    q = {"waist_yaw_joint": pose.get("W", 0.0), "neck_yaw_joint": pose.get("H", (0, 0))[0], "neck_pitch_joint": pose.get("H", (0, 0))[1]}
    for s, n in SIDE.items():
        q |= {f"{n}_{j}_joint": v for j, v in zip(NAMES_LEG, pose.get(s + "L", (0,) * 6))}
        q |= {f"{n}_{j}_joint": v for j, v in zip(NAMES_ARM, pose.get(s + "A", (0,) * 6))}
    return {k: math.radians(v) for k, v in q.items()}


README = """
## 関節の向きと名前（Unitree G1 の公開モデルと同じ並び）

- 全関節 0 で直立し、腕は真下。リンクの座標軸は、全関節 0 のとき骨盤（`pelvis`）と同じ向き（x 前・y 左・z 上）
- 符号は軸まわりの右ねじ。股ピッチ − = 太ももを前へ、ひざ + = 曲げる、足首ピッチ − = つま先を上げる、肩ピッチ − = 腕を前へ、ひじ − = 曲げる、
  股ロール・肩ロール = 左は + で外へ・右は − で外へ
- 足首ピッチのモーターはすねの中にあり、長さ 1:1 の平行リンクで足首を回す。`*_ankle_crank_joint` と `*_ankle_rod_joint` は見た目と質量のための連動関節で、
  学習に使うときは消しても動きはほとんど変わらない（2 つで片脚 約 0.25 kg）
- 腕をまっすぐ下ろすと手が股のモーターに当たるので、立ち姿勢では肩ロールを 13° 開き、ひじを 30° 曲げている

## モーターの値の根拠

- 最大トルク・無負荷回転数・出力軸換算の慣性は RobStride の規格表の値（RS04 120 N·m / 200 rpm、RS03 60 / 195、RS06 36 / 480、RS02 17 / 410、RS05 5.5 / 480）。首と爪は STS3215 12V（停動 2.94 N·m）
- 摩擦と粘性、kp・kv は実機で同定するまでの目安。実機ではモーター内蔵の MIT モード（位置・速度・Kp・Kd・トルクの指令）に、同じ kp・kv を初期値として入れられる
- MuJoCo の位置サーボは、速く回っているときにトルクが下がること（T–N 曲線）を表さない。`tools/sim_check.py` は、出したトルクと速度が規格の範囲に入っているかを記録して調べる

## センサ（MJCF）

- `imu` サイト: 胴体（腰ヨーの上）の床。骨盤の姿勢が要るときは、腰ヨーの角度の分だけ回して使う
- `head_camera`: D435i のカラーカメラの位置（縦の画角 42°）。`*_foot_site` は足首の真下の足裏、`*_hand_site` は爪の間
"""

_q0 = q_from_pose(POSES["stand"])
project.robot = RobotSpec(
    name="kenzu_humanoid", base="pelvis", joints=_joints(p), link_of=_link_of, zero_pose={}, collisions=_collisions, pose_from_q=pose_from_q, home_q=_q0, sites=_sites, imu_site="imu",
    foot_links=["left_ankle_roll_link", "right_ankle_roll_link"], readme_extra=README, visual=lambda i: not i.part.startswith("scr_"),
    extra_files=[str(Path(__file__).resolve().parent.parent / "tools" / "sim_check.py")])
