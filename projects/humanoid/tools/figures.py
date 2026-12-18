"""説明用の図を out/img/ に作る（PyVista と matplotlib）。
  python projects/humanoid/tools/figures.py [hero] [dims] [inside] [steps] [wiring]        # kenzu のフォルダで。引数なしなら全部
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parents[1]))
from kenzu.assembly import Inst, Rx, Ry, Rz, T                        # noqa: E402
from kenzu.build import load_project                                   # noqa: E402
from kenzu.geom import as_shape, to_mesh                               # noqa: E402
from kenzu import render as _r                                         # noqa: E402,F401  （日本語フォントの設定）
import matplotlib.pyplot as plt                                       # noqa: E402
import pyvista as pv                                                  # noqa: E402

pv.OFF_SCREEN = True
prj = load_project(HERE / "project.py")
sys.path.insert(0, str(HERE))
from hum.body import A as POSES, HIP_H0, arms, both, stance            # noqa: E402

p = prj.p
OUT = HERE / "out" / "img"
OUT.mkdir(parents=True, exist_ok=True)
_M = {}


def mesh(n):
    if n not in _M:
        _M[n] = to_mesh(as_shape(prj.parts[n].fn(p)), tol=0.08, ang=0.18)
    return _M[n]


def real_color(d):
    """印刷したときの色: 構造 = 黒い PAHT-CF、外装 = 白い ASA"""
    return "#2a2e34" if d.kind == "printed" and d.material != "ASA" else d.color


def shot(insts, view, size=(900, 1200), real=False, zoom=1.0, bg="#ffffff", scale=None, center=None, floor=False, ghost=(), edges=True, off=None, up=(0, 0, 1), light=True):
    """画像（配列）を返す。off = {インスタンス名: ずらす量}"""
    pl = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    pl.set_background(bg)
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for i in insts:
        d = prj.parts[i.part]
        if d.kind in ("mass", "zone"):
            continue
        m = mesh(i.part).copy()
        M = i.M if off is None or i.name not in off else T(*off[i.name]) @ i.M
        m.apply_transform(M)
        lo, hi = np.minimum(lo, m.bounds[0]), np.maximum(hi, m.bounds[1])
        g = any(q in i.name for q in ghost)
        q = pv.wrap(m)
        pl.add_mesh(q, color=real_color(d) if real else d.color, opacity=0.16 if g else 1.0, ambient=0.22, diffuse=0.78, specular=0.35 if real else 0.15, specular_power=22)
        if edges and not g:
            pl.add_mesh(q.extract_feature_edges(38, boundary_edges=False, non_manifold_edges=False, manifold_edges=False), color="#0c0e10" if not real else "#000000", line_width=1.0, opacity=0.55)
    c = (lo + hi) / 2 if center is None else np.asarray(center, float)
    v = np.asarray(view, float)
    v = v / np.linalg.norm(v)
    R = float(np.linalg.norm(hi - lo)) / 2
    if floor:
        g = pv.Plane(center=(c[0], c[1], lo[2] - 0.6), direction=(0, 0, 1), i_size=R * 3.2, j_size=R * 3.2)
        pl.add_mesh(g, color="#e6e9ed", ambient=0.5, diffuse=0.5)
    key = pv.Light(position=tuple(c + np.array([1.2, -0.7, 1.6]) * R * 4), focal_point=tuple(c), intensity=0.80)
    fill = pv.Light(position=tuple(c + np.array([1.0, 1.6, 0.5]) * R * 4), focal_point=tuple(c), intensity=0.42 if not real else 0.55)
    back = pv.Light(position=tuple(c + np.array([-1.5, 0.3, 0.8]) * R * 4), focal_point=tuple(c), intensity=0.38)
    for li in (key, fill, back):
        pl.add_light(li)
    if floor:
        key.positional = False
        pl.enable_shadows()
    pl.camera_position = [tuple(c + v * R * 5), tuple(c), up]
    pl.enable_parallel_projection()
    asp = size[0] / size[1]
    e1 = np.cross(up, v)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(v, e1)
    h = (hi - lo) / 2
    sc = max(float(np.abs(h) @ np.abs(e2)), float(np.abs(h) @ np.abs(e1)) / asp) * 1.04 if scale is None else scale
    pl.camera.parallel_scale = sc / zoom
    pl.enable_anti_aliasing("ssaa")
    img = pl.screenshot(return_img=True)
    pl.close()
    return img, dict(c=c, e1=e1, e2=e2, scale=sc / zoom, size=size)


def to_px(info, P):
    """3D の点 → 画像の画素"""
    w, h = info["size"]
    k = h / 2 / info["scale"]
    d = np.asarray(P, float) - info["c"]
    return np.array([w / 2 + d @ info["e1"] * k, h / 2 - d @ info["e2"] * k])


def lay(pose, hide=()):
    P = POSES[pose] if isinstance(pose, str) else pose
    return [i for i in prj.layout_fn(p, P) if prj.parts[i.part].kind not in ("mass", "zone") and not any(h in i.name for h in hide)]


def hero():
    walk = {**POSES["walk_L"], "H": (12, 4)}
    k = dict(real=True, bg="#f3f5f7", scale=840)
    a, _ = shot(lay("stand"), (1, -0.62, 0.16), (800, 1500), center=(40, 0, 800), **k)
    b, _ = shot(lay(walk), (1, -1.35, 0.14), (860, 1500), center=(0, 0, 780), **k)
    c, _ = shot(lay("stand"), (-1, 0.75, 0.2), (800, 1500), center=(0, 0, 800), **k)
    from PIL import Image
    Image.fromarray(np.hstack([a, b, c])).save(OUT / "hero.png")


def dims():
    """主な寸法（正面と右から。同じ縮尺で横に並べる）"""
    I = lay("straight")
    H = dict(top=HIP_H0 + 777.4, sh=HIP_H0 + p.sh_z, hip=HIP_H0, knee=HIP_H0 - p.L_thigh, ank=p.ank_h + p.ank_d)
    w1, w2, h = 1150, 640, 1500
    i1, n1 = shot(I, (1, 0, 0), (w1, h), scale=905, center=(20, 60, 822))
    i2, n2 = shot(I, (0, -1, 0), (w2, h), scale=905, center=(20, 0, 822))
    fig = plt.figure(figsize=((w1 + w2) / 100, h / 100))
    a = fig.add_axes([0, 0, 1, 1])
    a.imshow(np.hstack([i1, i2]))
    a.axis("off")
    arrow = dict(arrowstyle="<->", color="#333333", lw=1.3, shrinkA=0, shrinkB=0)

    def dim(P, Q, t, v=0, rot=0):
        A_, B_ = (to_px((n1, n2)[v], q) + np.array([v * w1, 0]) for q in (P, Q))
        a.annotate("", A_, B_, arrowprops=arrow)
        a.text((A_[0] + B_[0]) / 2, (A_[1] + B_[1]) / 2, t, fontsize=14, ha="center", va="center", rotation=rot, bbox=dict(fc="white", ec="none", pad=1.5))

    def line(P, Q, v=0):
        A_, B_ = (to_px((n1, n2)[v], q) + np.array([v * w1, 0]) for q in (P, Q))
        a.plot([A_[0], B_[0]], [A_[1], B_[1]], color="#8a9099", lw=0.8, ls=(0, (4, 3)))
    X, ya, yb = 200, 480, 570
    for z in (0, H["ank"], H["knee"], H["hip"], H["sh"], H["top"]):
        line((X, 190, z), (X, yb + 15, z))
    for z0, z1, t in ((0, H["ank"], f"{H['ank']:.0f}"), (H["ank"], H["knee"], f"すね {p.L_shank:.0f}"), (H["knee"], H["hip"], f"太もも {p.L_thigh:.0f}"), (H["hip"], H["sh"], f"{p.sh_z:.0f}"), (H["sh"], H["top"], f"{H['top'] - H['sh']:.0f}")):
        dim((X, ya, z0), (X, ya, z1), t, rot=90)
    dim((X, yb, 0), (X, yb, H["top"]), f"全高 {H['top']:.0f}", rot=90)
    dim((X, -p.arm_y, H["top"] + 34), (X, p.arm_y, H["top"] + 34), f"肩の中心 {2 * p.arm_y:.0f}")
    dim((X, -p.hip_y, -38), (X, p.hip_y, -38), f"脚の中心 {2 * p.hip_y:.0f}")
    for s in (-1, 1):
        line((X, s * p.arm_y, H["sh"]), (X, s * p.arm_y, H["top"] + 50))
        line((X, s * p.hip_y, 60), (X, s * p.hip_y, -52))
    dim((-p.foot_back, 0, -38), (p.foot_front, 0, -38), f"足 {p.foot_back + p.foot_front:.0f}", 1)
    dim((-84, 0, H["top"] + 34), (108, 0, H["top"] + 34), "胴 192", 1)
    a.text(20, 26, "正面（脚をまっすぐ伸ばしたとき、mm）", fontsize=17, va="center", fontweight="bold")
    a.text(w1 + 20, 26, "右から", fontsize=17, va="center", fontweight="bold")
    fig.savefig(OUT / "dimensions.png", dpi=78)
    plt.close(fig)


def inside():
    """外装を外して中を見る図"""
    H = ("cover_", "head_front", "head_back", "estop", "pivot")
    I = [i for i in lay("stand", H) if i.group in ("torso", "base", "head", "neck") or i.name.startswith(("L_sh_p", "R_sh_p", "L_hip_pitch", "R_hip_pitch"))]
    cam = [((1, -0.55, 0.22), "前から（外装なし）", {"camera": "RealSense D435i", "neck_pitch_servo": "首 STS3215 ×2", "L_sh_pitch_m": "肩ピッチ RS06", "can_hub": "USB-CAN ハブ", "jetson": "Jetson Orin Nano Super", "power_board": "電源基板", "waist_m": "腰ヨー RS03", "R_hip_pitch_m": "股ピッチ RS04（左右の背中合わせ）"}),
           ((-1, 0.55, 0.25), "後ろから（電池室の口）", {"servo_drv": "サーボドライバ", "dcdc": "DC-DC 48 → 12 V", "battery0": "電池 6S 8 Ah ×2（直列）", "frame2": "アルミフレーム 2020 ×4", "torso_base": "床（IMU は前のくぼみ）", "waist_can": "腰のハウジング"})]
    W, Hh = 1250, 1300
    fig = plt.figure(figsize=(2 * W / 100, (Hh + 70) / 100))
    for k, (v, t, lb) in enumerate(cam):
        img, info = shot(I, v, (W, Hh), zoom=0.97)
        a = fig.add_axes([k * 0.5, 0, 0.5, Hh / (Hh + 70)])
        a.imshow(img)
        a.axis("off")
        a.set_xlim(0, W), a.set_ylim(Hh, 0)
        a.text(30, -10, t, fontsize=22, fontweight="bold", va="bottom")
        L, R = [], []
        for n, s in lb.items():
            i = next(q for q in I if q.name == n)
            m = mesh(i.part).copy()
            m.apply_transform(i.M)
            q = to_px(info, m.bounds.mean(0))
            (R if q[0] > W / 2 else L).append((s, q))
        for lab, x, ha in ((L, 30, "left"), (R, W - 30, "right")):
            for (s, q), y in zip(lab, _place(lab, Hh, 50)):
                a.annotate(s, q, (x, y), fontsize=16, ha=ha, va="center", zorder=5, arrowprops=dict(arrowstyle="-", color="#c0392b", lw=1.1, shrinkA=2, shrinkB=0), bbox=dict(fc="white", ec="#b9bec5", lw=0.7, pad=2.5))
    fig.savefig(OUT / "inside.png", dpi=70)
    plt.close(fig)


# 表示名（買うもの）。印刷部品は部品名をそのまま書く
NAMES = {"waist_m": "RS03", "hip_pitch_m": "RS04", "hip_roll_m": "RS04", "hip_yaw_m": "RS03", "knee_m": "RS04", "ankle_pitch_m": "RS03", "ankle_roll_m": "RS02", "sh_pitch_m": "RS06", "sh_roll_m": "RS06", "sh_yaw_m": "RS02", "elbow_m": "RS02", "wrist_m": "RS05",
         "grip_servo": "STS3215", "neck_yaw_servo": "STS3215（ヨー）", "neck_pitch_servo": "STS3215（ピッチ）", "battery0": "電池 6S 8Ah ×2", "power_board": "電源基板", "jetson": "Jetson", "can_hub": "USB-CAN ハブ", "dcdc": "DC-DC", "frame0": "2020 フレーム ×4", "imu": "IMU", "camera": "D435i", "servo_drv": "サーボドライバ",
         "waist_brg": "6812ZZ", "hip_yaw_brg": "6812ZZ", "hip_roll_brg": "6806ZZ", "knee_brg": "6806ZZ", "ankle_brg_o": "6001ZZ ×2", "ankle_bolt": "ショルダーボルト Φ12×60", "ankle_roll_brg": "6804ZZ", "sh_roll_brg": "6804ZZ", "el_brg": "6804ZZ", "neck_brg": "6806ZZ", "ankle_rod": "ロッドエンド M8 ＋ M8 ねじ棒", "sole": "靴底（ゴム 5 mm）"}

# (題, 見る向き, {部品の並び: ずらす量}, 説明)
STEPS = [
    ("1  骨盤と腰", (1, -1.1, 0.75), {"pelvis_L": (0, 0, 0), "pelvis_R": (0, -110, 0), "L_hip_pitch_m": (0, -62, 0), "R_hip_pitch_m": (0, -48, 0), "waist_m": (0, -55, 95), "waist_can": (0, -55, 175), "waist_brg": (0, -55, 235), "waist_collar": (0, -55, 262)},
     "RS04 を左右の骨盤へ内側から入れ、M4×10 を 10 本ずつ。背中合わせにして\nM6×120 の通しボルト 4 本。腰の RS03 はハウジングへ下から入れる。"),
    ("2  股", (1, 1.1, 0.6), {"L_hip_bracket": (0, 0, 0), "L_hip_roll_m": (110, 0, 0), "L_hip_roll_out": (110, 0, 0), "L_hip_roll_brg": (-45, 0, 0), "L_hip_yoke": (0, 0, -120), "L_hip_pivot": (-70, 0, -120), "L_hip_collar": (0, 0, -175), "L_hip_yaw_brg": (0, 0, -202)},
     "股ブラケットを股ピッチの出力へ M5×20 ×9（ロールの RS04 を入れる前に）。RS04 は前から\n入れ、後ろから M4×20 ×8。U は下から 3.3 mm 前へずらして入れ、戻してピンにはめる →\n前から M5×16 ×6、後ろから軸受ピン。"),
    ("3  太もも", (1, 1.2, 0.35), {"L_thigh_upper": (0, 0, 30), "L_hip_yaw_m": (0, 110, -60), "L_thigh_lower": (0, 0, -90), "L_knee_m": (0, 125, -90), "L_knee_out": (0, 125, -90), "L_knee_brg": (0, -55, -90)},
     "ヨーの RS03 を下から入れ、上のリングから M4×14 ×8。ひざの RS04 は外側から。\n上下の筒は M5×16 ×8（ナットは差し込みの中から先に入れておく）。"),
    ("4  すねと足首", (1, 1.2, 0.35), {"L_knee_yoke": (0, 0, 75), "L_knee_pivot": (0, -55, 75), "L_shank_upper": (0, 0, 0), "L_ankle_pitch_m": (0, 110, 0), "L_ankle_pitch_out": (0, 110, 0), "L_ankle_crank": (0, 165, 0), "L_ankle_rod": (0, 215, 0), "L_shank_lower": (0, 0, -70), "L_ankle_block": (0, 0, -135), "L_ankle_bolt": (0, 95, -135), "L_ankle_brg_o": (0, 45, -135), "L_ankle_brg_i": (0, -45, -135)},
     "ひざの U をすねの天板へ M5×20 ×6（ひざに付ける前に）。足首の RS03 は\n外側から。ロッドは目の中心どうしを 188 mm に合わせる。"),
    ("5  足", (1, 1.1, 0.6), {"L_ankle_block": (0, 0, 0), "L_ankle_roll_m": (80, 0, 0), "L_ankle_roll_out": (80, 0, 0), "L_ankle_roll_brg": (-40, 0, 0), "L_foot": (0, 0, -70), "L_ankle_pivot": (-70, 0, -70), "L_sole": (0, 0, -110)},
     "ロールの RS02 を前から入れ、後ろから M3×25 ×6。足は下からかぶせ、\n前から M4×14 ×6 ＋ピン Φ4 ×3、後ろから軸受ピン。靴底は接着。"),
    ("6  腕", (1, 1.1, 0.35), {"sm_L": (0, -80, 55), "L_sh_pitch_m": (0, -150, 55), "L_sh_pitch_out": (0, -150, 55), "L_sh_bracket": (0, 0, 55), "L_sh_roll_m": (85, 0, 55), "L_sh_roll_out": (85, 0, 55), "L_sh_roll_brg": (-30, 0, 55), "L_sh_yoke": (0, 0, 0), "L_sh_pivot": (-55, 0, 0), "L_sh_yaw_m": (0, 90, -40), "L_sh_yaw_out": (0, 90, -40), "L_uarm_upper": (0, 0, -35),
                                  "L_uarm_lower": (0, 0, -75), "L_elbow_m": (0, 75, -75), "L_elbow_out": (0, 75, -75), "L_el_brg": (0, -30, -75), "L_el_yoke": (0, 0, -120), "L_el_pivot": (0, -55, -120), "L_forearm": (0, 0, -155), "L_wrist_m": (95, 0, -155), "L_wrist_out": (95, 0, -155), "L_wrist_disc": (0, 0, -175), "L_palm": (0, 0, -195), "L_grip_servo": (0, 0, -265), "L_jaw": (70, 0, -265)},
     "肩ブラケットを肩ピッチの出力へ M4×14 ×6（ロールの RS06 を入れる前に）→ U → 上腕\n（ヨーの RS02）→ ひじの RS02 → 前腕（手首の RS05）。作りは脚と同じ。\nグリッパは STS3215 の両面のホーンへ M3×6。"),
    ("7  胴体", (1, -1.0, 0.55), {"torso_base": (0, 0, -70), "core_box": (0, 0, 0), "battery0": (-150, 0, 0), "battery1": (-150, 0, 0), "power_board": (95, 0, 0), "deck": (0, 0, 90), "jetson": (0, 0, 140), "panel": (130, 0, 60), "can_hub": (175, 0, 60), "dcdc": (85, 0, 60), "torso_top": (0, 0, 130), "frame0": (0, 0, 0), "frame1": (0, 0, 0), "frame2": (0, 0, 0), "frame3": (0, 0, 0), "imu": (110, 0, -40)},
     "床 → フレーム 4 本（下から M5×25）→ 電池室（上から）→ 棚 → パネル → 首の台。\n電池は後ろから入れ、背中の下の外装がふたになる。"),
    ("8  頭", (1, -0.9, 0.35), {"neck_yaw_servo": (0, 0, -70), "neck_brg": (0, 0, -35), "neck_post": (0, 0, 0), "neck_pitch_servo": (75, 0, 0), "head_frame": (0, 0, 50), "camera": (60, 0, 50), "visor": (150, 0, 50), "head_front": (110, 0, 50), "head_back": (-110, 0, 50)},
     "首ヨーのサーボは台の下から。首の柱をホーンへ M3×8 ×4（上から長いドライバ）。\n外装は前、後ろの順にかぶせ、下から M3×10 を 4 本。"),
]


def _place(lab, h, gap):
    """左右の端に並べる札の高さ（重ならないように）"""
    lab.sort(key=lambda q: q[1][1])
    y = [q[1][1] for q in lab]
    for _ in range(200):
        for i in range(1, len(y)):
            d = gap - (y[i] - y[i - 1])
            if d > 0:
                y[i] += d / 2
                y[i - 1] -= d / 2
        y = [min(max(v, gap / 2), h - gap / 2) for v in y]
    return y


def steps():
    """分解図（8 枚）"""
    I0 = {i.name: i for i in lay({"B": (0, HIP_H0, 0)})}
    W, Hh = 1180, 900
    fig = plt.figure(figsize=(19.2, 33.6))
    for k, (title, v, off, txt) in enumerate(STEPS):
        I = [I0[n] for n in off]
        I += [i for q, i in I0.items() if "__scr" in q and q.split("__")[0] in off and prj.parts[i.part].kind == "purchased"]
        o = dict(off) | {i.name: off[i.name.split("__")[0]] for i in I if "__scr" in i.name}
        img, info = shot(I, v, (W, Hh), off=o, zoom=0.97)
        a = fig.add_axes([0.01 + (k % 2) * 0.5, 0.775 - (k // 2) * 0.25, 0.48, 0.2])
        a.imshow(img)
        a.axis("off")
        a.set_xlim(0, W), a.set_ylim(Hh, 0)
        a.text(0, -12, title, fontsize=27, fontweight="bold", va="bottom")
        a.text(0, Hh + 12, txt, fontsize=15, va="top", linespacing=1.4)
        L, R = [], []
        for n in off:
            b = n[2:] if n[:2] in ("L_", "R_") else n
            if b.endswith("_out") or b in ("frame1", "frame2", "frame3", "battery1", "ankle_brg_i"):
                continue
            t = NAMES.get(b) or I0[n].part.removesuffix("_L").removesuffix("_R")
            m = mesh(I0[n].part).copy()
            m.apply_transform(T(*off[n]) @ I0[n].M)
            q = to_px(info, m.bounds.mean(0))
            (R if q[0] > W / 2 else L).append((t, q))
        for lab, x, ha in ((L, 6, "left"), (R, W - 6, "right")):
            for (t, q), y in zip(lab, _place(lab, Hh, 46)):
                a.annotate(t, q, (x, y), fontsize=15, ha=ha, va="center", zorder=5, arrowprops=dict(arrowstyle="-", color="#c0392b", lw=1.1, shrinkA=2, shrinkB=0), bbox=dict(fc="white", ec="#b9bec5", lw=0.7, pad=2.5))
    fig.savefig(OUT / "assembly_steps.png", dpi=72)
    plt.close(fig)


def wiring():
    """電源と通信の系統図"""
    fig, ax = plt.subplots(figsize=(17, 9))
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 92)
    ax.axis("off")
    RED, BLU, GRN, GRY = "#c0392b", "#1f5fae", "#2e7d4f", "#555555"

    def bx(x, y, w, h, t, c="#f4f6f8", ec="#444444", fs=10.5):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec=ec, lw=1.2, zorder=3))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, zorder=4, linespacing=1.35)

    def ln(P, c, lw=2.0, ls="-"):
        ax.plot([q[0] for q in P], [q[1] for q in P], color=c, lw=lw, ls=ls, zorder=2, solid_capstyle="round")
    bx(2, 70, 17, 10, "電池 6S 8Ah ×2\n直列 44.4V", "#dbe9f7")
    bx(25, 70, 17, 10, "XT90-S（主電源）\n＋ 80A ヒューズ", "#fdebd0")
    bx(48, 64, 20, 22, "RobStride\n電源基板\n20A × 4 系統\n回生の放電", "#fadbd8")
    bx(48, 50, 20, 8, "非常停止（背中）\n＋ 無線の非常停止", "#f5b7b1")
    bx(25, 50, 17, 8, "放電抵抗\n5Ω 100W", "#fdebd0")
    ln([(19, 75), (25, 75)], RED, 3.5), ln([(42, 75), (48, 75)], RED, 3.5), ln([(58, 58), (58, 64)], GRY, 1.5), ln([(42, 54), (45, 54), (45, 67), (48, 67)], RED)
    bx(2, 30, 19, 10, "DC-DC\n48V → 12V 20A", "#fdebd0")
    bx(27, 26, 22, 18, "Jetson\nOrin Nano Super", "#d5f0dd")
    bx(57, 28, 20, 14, "USB-CAN ハブ\n5 系統 1Mbps", "#d6e4f5")
    ln([(50, 64), (50, 47), (11.5, 47), (11.5, 40)], RED), ln([(21, 35), (27, 35)], RED), ln([(49, 35), (57, 35)], BLU)
    bx(2, 8, 19, 9, "RealSense D435i", "#e8e8e8")
    bx(25, 8, 13, 9, "IMU\nBNO085", "#e8e8e8")
    bx(42, 8, 20, 9, "サーボドライバ", "#e8e8e8")
    bx(68, 8, 37, 9, "STS3215 ×4\n（首ヨー・首ピッチ・爪の左右）", "#e8e8e8")
    ln([(11.5, 17), (11.5, 22), (31, 22), (31, 26)], BLU), ln([(34, 17), (34, 26)], BLU), ln([(47, 26), (47, 17)], BLU), ln([(62, 12.5), (68, 12.5)], GRN), ln([(21, 32), (23.2, 32), (23.2, 5), (52, 5), (52, 8)], RED)
    rows = [("左脚", ["股ピッチ\nRS04", "股ロール\nRS04", "股ヨー\nRS03", "ひざ\nRS04", "足首ピッチ\nRS03", "足首ロール\nRS02"], 80), ("右脚", ["股ピッチ\nRS04", "股ロール\nRS04", "股ヨー\nRS03", "ひざ\nRS04", "足首ピッチ\nRS03", "足首ロール\nRS02"], 67),
            ("左腕", ["肩ピッチ\nRS06", "肩ロール\nRS06", "肩ヨー\nRS02", "ひじ\nRS02", "手首\nRS05"], 54), ("右腕", ["肩ピッチ\nRS06", "肩ロール\nRS06", "肩ヨー\nRS02", "ひじ\nRS02", "手首\nRS05"], 41), ("腰", ["腰ヨー\nRS03"], 28)]
    for k, (t, ms, y) in enumerate(rows):
        x0 = 93
        ax.text(x0, y + 9.6, t, ha="left", va="center", fontsize=12, fontweight="bold")
        for j, m in enumerate(ms):
            bx(x0 + j * 12.8, y, 11.2, 8, m, "#ffffff", fs=9.5)
            if j:
                ln([(x0 + j * 12.8 - 1.6, y + 5.5), (x0 + j * 12.8, y + 5.5)], RED), ln([(x0 + j * 12.8 - 1.6, y + 2.5), (x0 + j * 12.8, y + 2.5)], BLU)
        yp = 84 - k * 4.5 if k < 4 else 70.5
        xr = 79 + k * 1.2
        ln([(68, yp), (xr, yp), (xr, y + 6.2), (x0, y + 6.2)], RED)
        yc = 40.5 - k * 2.6
        xb = 88 - k * 1.1
        ln([(77, yc), (xb, yc), (xb, y + 1.6), (x0, y + 1.6)], BLU)
    for c, t, y in ((RED, "電源（44 V 系・12 V 系）", 19), (BLU, "通信（CAN・USB・I2C）", 14.5), (GRN, "サーボのシリアル", 10)):
        ln([(118, y), (124, y)], c, 3)
        ax.text(126, y, t, va="center", fontsize=11.5)
    ax.text(2, 88, "電源と通信の系統", fontsize=16, fontweight="bold")
    fig.savefig(OUT / "wiring.png", dpi=95, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    F = dict(hero=hero, dims=dims, inside=inside, steps=steps, wiring=wiring)
    for n in (sys.argv[1:] or list(F)):
        F[n]()
        print(n, flush=True)
