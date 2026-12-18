"""全身の配置（関節角 → 部品の位置）、逆運動学、検査する姿勢。

姿勢の辞書（角度は度。符号はすべて右ねじ = URDF と同じ）
  LL / RL = 脚 (股ピッチ, 股ロール, 股ヨー, ひざ, 足首ピッチ, 足首ロール)
  LA / RA = 腕 (肩ピッチ, 肩ロール, 肩ヨー, ひじ, 手首, 爪の開き)
  W = 腰ヨー、H = (首ヨー, 首ピッチ)
  B = 骨盤（股の中心）の位置と前傾 (x, z, 前傾)。床を z = 0 とする。省略すると原点
"""
from .base import *                     # noqa: F401,F403
from .base import math, np
from .arm import ARM_J, arm_insts
from .head import HEAD_J, head_insts
from .leg import LEG_J, leg_frames, leg_insts, pelvis_insts
from .torso import torso_insts, z_base
from .screws import SETS, add_screws

LEG0 = (0, 0, 0, 0, 0, 0)
ARM0 = (0, 0, 0, 0, 0, 0)


# ------------------------------------------------------------ ねじ・配線の質量（外形なし。組み立てたら実測に置き換える）
def _lump(name, g, desc):
    project.part(name, kind="mass", mass_g=g, desc=desc, qty=1)(lambda p: Sphere(5.0))


LUMPS = {"hw_pelvis": (260.0, "骨盤のねじ・配線・中継コネクタ"), "hw_torso": (520.0, "胴体のねじ・T ナット・電源配線・USB ケーブル"),
         "hw_hip": (95.0, "股のねじ・配線（片脚）"), "hw_thigh": (130.0, "太もものねじ・配線（片脚）"), "hw_shank": (110.0, "すねのねじ・配線（片脚）"), "hw_foot": (45.0, "足首・足のねじ・配線（片脚）"),
         "hw_uarm": (70.0, "上腕のねじ・配線（片腕）"), "hw_farm": (40.0, "前腕のねじ・配線（片腕）"), "hw_head": (30.0, "頭のねじ・配線")}
for _n, (_g, _d) in LUMPS.items():
    _lump(_n, _g, _d)


@project.layout
def layout(p, pose):
    I = np.eye(4)
    W = Rz(pose.get("W", 0.0))
    LL, RL = pose.get("LL", LEG0), pose.get("RL", LEG0)
    LA, RA = pose.get("LA", ARM0), pose.get("RA", ARM0)
    H = pose.get("H", (0, 0))
    bx, bz, bp = pose.get("B", (0.0, 0.0, 0.0))
    MB = T(bx, 0, bz) @ Ry(bp)
    out = pelvis_insts(p) + leg_insts(p, LL, "L") + leg_insts(p, RL, "R") + torso_insts(p, pose.get("W", 0.0))
    out += arm_insts(p, LA, "L", W) + arm_insts(p, RA, "R", W) + head_insts(p, H, W)
    out = add_screws(out)
    # 質量だけの点
    from .arm import arm_frames
    from .head import head_frames
    S = S_Y
    out.append(Inst("hw_pelvis", "hw_pelvis", T(0, 0, 30), "base"))
    out.append(Inst("hw_torso", "hw_torso", W @ T(10, 0, z_base(p)[1] + 150), "torso"))
    out.append(Inst("hw_head", "hw_head", W @ head_frames(p, H)[2] @ T(0, 0, 60), "head"))
    for side, q, qa in (("L", LL, LA), ("R", RL, RA)):
        ql = q if side == "L" else (q[0], -q[1], -q[2], q[3], q[4], -q[5])
        qb = qa if side == "L" else (qa[0], -qa[1], -qa[2], qa[3], -qa[4], qa[5])
        F, A = leg_frames(p, ql), arm_frames(p, qb)
        E = S if side == "R" else I
        for n, M, lk in (("hw_hip", F[2] @ T(0, 0, -40), "2"), ("hw_thigh", F[3] @ T(0, 0, -p.L_thigh * 0.55), "3"),
                         ("hw_shank", F[4] @ T(0, 0, -p.L_shank * 0.4), "4"), ("hw_foot", F[5] @ T(0, 0, -p.ank_d * 0.6), "5")):
            out.append(Inst(f"{side}_{n}", n, E @ M @ E, f"{side}{lk}"))
        for n, M, lk in (("hw_uarm", A[3] @ T(0, 0, -p.L_uarm * 0.5), "a3"), ("hw_farm", A[4] @ T(0, 0, -p.L_farm * 0.5), "a4")):
            out.append(Inst(f"{side}_{n}", n, W @ E @ M @ E, f"{side}{lk}"))
    if "B" in pose:
        for i in out:
            i.M = MB @ i.M
    return out


# ------------------------------------------------------------ 逆運動学
def leg_fk(p, q, side="L"):
    """足首ロール軸の中心と、足の向き（骨盤座標、mm）"""
    ql = q if side == "L" else (q[0], -q[1], -q[2], q[3], q[4], -q[5])
    M = leg_frames(p, ql)[6]
    if side == "R":
        M = S_Y @ M @ S_Y
    return M


def leg_ik(p, M, side="L"):
    """足（足首ロール軸の中心 = 原点、x 前・z 上）の姿勢 M（骨盤座標）→ 脚の 6 関節 [度]。

    股の 3 軸は 1 点で交わり、足首はピッチ軸の ank_d 下にロール軸がある。
    ロール軸 → ピッチ軸の向き（足首ブロック）は足首ロールの角度で決まるので、まずそれを数値で解く（1 変数）。"""
    if side == "R":
        q = leg_ik(p, S_Y @ M @ S_Y, "L")
        return (q[0], -q[1], -q[2], q[3], q[4], -q[5])
    h = np.array([0.0, p.hip_y, 0.0])
    Rf, pf = M[:3, :3], M[:3, 3]

    def solve(ar):
        # 足首ブロックの向き = 足の向き × Rx(−ar)
        Rb = Rf @ Rx(-ar)[:3, :3]
        pa = pf + Rb @ np.array([0, 0, p.ank_d])                  # ピッチ軸の中心
        v = h - pa                                                 # 足首 → 股
        return Rb, pa, v

    # ひざから下の面（y 軸 = 足首ブロックの y 軸）に股の中心が入る条件: v·(Rb y) = 0
    def g(ar):
        Rb, _, v = solve(ar)
        return float(v @ Rb[:, 1])
    ar = 0.0
    for _ in range(30):
        e = 1e-4
        d = (g(ar + e) - g(ar - e)) / (2 * e)
        s = g(ar) / d
        ar -= max(-15, min(15, s))
        if abs(s) < 1e-9:
            break
    Rb, pa, v = solve(ar)
    L1, L2 = p.L_thigh, p.L_shank
    d = float(np.linalg.norm(v))
    c = (L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2)
    if abs(c) > 1:
        raise ValueError("脚が届かない")
    knee = math.pi - math.acos(c)                                  # + で曲がる
    # すねの向き: 足首ブロック座標で v の角度
    vb = Rb.T @ v
    phi = math.atan2(vb[0], vb[2])                                  # 前へ傾く向きを +（+y まわり）
    beta = math.asin(max(-1, min(1, L1 * math.sin(knee) / d)))        # 足首での、すねと v のなす角
    shank = phi + beta                                              # すねの傾き（+y まわり、ひざが前）
    ankle = -shank
    Rs = Rb @ Ry(math.degrees(shank))[:3, :3]
    Rt = Rs @ Ry(-math.degrees(knee))[:3, :3]                        # 太もも
    # Rt = Ry(hp) Rx(hr) Rz(hy)
    hr = math.asin(max(-1, min(1, -Rt[1, 2])))
    hp = math.atan2(Rt[0, 2], Rt[2, 2])
    hy = math.atan2(Rt[1, 0], Rt[1, 1])
    return tuple(map(float, (math.degrees(hp), math.degrees(hr), math.degrees(hy), math.degrees(knee), math.degrees(ankle), ar)))


def stance(p, h, dx=0.0, dy=0.0, roll=0.0, yaw=0.0, side="L", pitch=0.0):
    """股の高さ h（床から）で、足を床に平らに置いたときの脚の角度。dx, dy = 股の真下からのずれ（dy は外向き +）"""
    s = 1 if side == "L" else -1
    M = T(dx, s * (p.hip_y + dy), -(h - p.ank_h)) @ Rz(s * yaw)
    return leg_ik(p, Ry(-pitch) @ Rx(-roll) @ M, side)


HIP_H0 = p.L_thigh + p.L_shank + p.ank_d + p.ank_h                    # まっすぐ立ったときの股の高さ（822）

# 立ち姿勢: ひざを少し曲げ、腕は体の横に少し開く（まっすぐ下ろすと手が股のモーターに当たる）
H_STAND = 800.0
ARM_REST_L, ARM_REST_R = (12.0, 13.0, 0.0, -30.0, 0.0, 10.0), (12.0, -13.0, 0.0, -30.0, 0.0, 10.0)


def both(h, dx=0.0, dy=0.0, yaw=0.0, pitch=0.0):
    """両足を床に平らに置く。h = 股の高さ、dx = 足首を股より前に出す量、dy = 外へ開く量、yaw = つま先を外へ、pitch = 骨盤の前傾"""
    return {"LL": stance(p, h, dx, dy, yaw=yaw, side="L", pitch=pitch), "RL": stance(p, h, dx, dy, yaw=yaw, side="R", pitch=pitch), "B": (-dx, h, pitch)}


def arms(L=ARM_REST_L, R=None):
    R = (L[0], -L[1], -L[2], L[3], -L[4], L[5]) if R is None else R
    return {"LA": L, "RA": R}


# 関節の可動範囲 [度]。左の値（右はロール・ヨーの符号が逆）。検査で干渉がなかった範囲から、ぶつかる手前までに絞ってある
LIMITS = {
    "hip_pitch": (-125.0, 45.0), "hip_roll": (-10.0, 45.0), "hip_yaw": (-45.0, 45.0), "knee": (0.0, 120.0), "ankle_pitch": (-55.0, 40.0), "ankle_roll": (-20.0, 20.0),
    "waist": (-90.0, 90.0),
    "sh_pitch": (-180.0, 60.0), "sh_roll": (-5.0, 130.0), "sh_yaw": (-90.0, 90.0), "elbow": (-120.0, 5.0), "wrist": (-120.0, 120.0), "grip": (0.0, 60.0),
    "neck_yaw": (-90.0, 90.0), "neck_pitch": (-35.0, 45.0)}


def _mir(q):
    return (q[0], -q[1], -q[2], q[3], q[4], -q[5])


H0 = {"B": (0.0, HIP_H0, 0.0)}
S0 = both(H_STAND, dx=4.0)
project.poses = {
    "stand": {**S0, **arms(), "_desc": f"立つ（股の高さ {H_STAND:.0f}mm、ひざを少し曲げる）"},
    "straight": {**H0, "LL": LEG0, "RL": LEG0, **arms((0, 13, 0, 0, 0, 0)), "_desc": "脚をまっすぐ伸ばして立つ"},
    "squat": {**both(540.0, dx=45.0, dy=10.0, yaw=8.0, pitch=22.0), **arms((-75, 12, 0, -25, 0, 10)), "_desc": "しゃがむ（股の高さ 540mm）"},
    "deep_squat": {**both(476.0, dx=56.0, dy=20.0, yaw=8.0, pitch=26.0), **arms((-85, 12, 0, -20, 0, 10)), "_desc": "深くしゃがむ（股の高さ 476mm）"},
}
A = project.poses
A["walk_L"] = {"B": (0, 775.0, 0), "LL": stance(p, 775.0, 170.0, -36.0), "RL": stance(p, 775.0, -170.0, -36.0, side="R"), "W": -8.0,
               **arms((35, 13, 0, -35, 0, 10), (-25, -13, 0, -45, 0, 10)), "_desc": "歩く（歩幅 340mm の両端、左足が前）"}
A["walk_R"] = {"B": (0, 775.0, 0), "LL": stance(p, 775.0, -170.0, -36.0), "RL": stance(p, 775.0, 170.0, -36.0, side="R"), "W": 8.0,
               **arms((-25, 13, 0, -45, 0, 10), (35, -13, 0, -35, 0, 10)), "_desc": "歩く（右足が前）"}
A["swing"] = {"B": (0, 790.0, 0), "LL": (-55, 4, 0, 85, -25, -4), "RL": stance(p, 790.0, 0, -30.0, side="R"), **arms((30, 13, 0, -40, 0, 10), (-25, -13, 0, -40, 0, 10)), "_desc": "片足で立ち、左足を振り出す"}
A["step_up"] = {**H0, "LL": (-110, 5, 0, 115, -10, 0), "RL": LEG0, **arms((20, 13, 0, -60, 0, 10)), "_desc": "左ももを高く上げる（股 −110°、ひざ 115°）"}
A["wide"] = {**H0, "LL": (0, 25, 0, 0, 0, -20), "RL": (0, -25, 0, 0, 0, 20), **arms((0, 45, 0, -20, 0, 10)), "_desc": "足を左右に開く（股ロール 25°）"}
A["toe_out"] = {**both(760.0, dx=0.0, dy=10.0, yaw=45.0), **arms(), "_desc": "つま先を外へ 45°"}
A["toe_in"] = {**both(760.0, dx=0.0, dy=10.0, yaw=-30.0), **arms(), "_desc": "つま先を内へ 30°"}
A["kick_back"] = {**H0, "LL": (45, 5, 0, 90, 20, 0), "RL": LEG0, **arms(), "_desc": "左足を後ろへ（股 +45°、ひざ 90°）"}
A["split"] = {**H0, "LL": (-60, 3, 0, 20, 30, 0), "RL": (45, -3, 0, 5, -40, 0), **arms(), "_desc": "脚を前後に大きく開く"}
A["hip_abduct"] = {**H0, "LL": (0, 45, 0, 10, 0, 0), "RL": LEG0, **arms((0, 70, 0, 0, 0, 0), (0, -13, 0, 0, 0, 0)), "_desc": "左脚を横へ 45°"}
A["hip_adduct"] = {**H0, "LL": (-30, -10, 0, 30, 0, 10), "RL": (20, 10, 0, 10, -20, -10), **arms(), "_desc": "脚を内へ 10°（前後にずらして交差ぎみ）"}
A["ankle_lim1"] = {**H0, "LL": (-30, 8, 0, 60, -55, 20), "RL": (-30, -8, 0, 60, -55, -20), **arms(), "_desc": "足首の端（つま先上げ 55°・ロール 20°）"}
A["ankle_lim2"] = {**H0, "LL": (0, 8, 0, 10, 40, -20), "RL": (0, -8, 0, 10, 40, 20), **arms(), "_desc": "足首の端（つま先下げ 40°・ロール −20°）"}
A["arms_T"] = {**S0, **arms((0, 90, 0, 0, 0, 30)), "_desc": "腕を真横へ"}
A["arms_up"] = {**S0, **arms((-175, 12, 0, 0, 90, 45)), "_desc": "腕を真上へ"}
A["arms_front"] = {**S0, **arms((-85, 5, 0, 0, 90, 45)), "_desc": "腕を前へ（爪を開く）"}
A["arms_bent"] = {**S0, **arms((-45, 20, 0, -120, 0, 60)), "_desc": "ひじを 120° まで曲げる"}
A["hold_box"] = {**both(760.0, dx=6.0), **arms((-35, 12, 12, -70, 0, 20)), "H": (0, 25), "_desc": "箱を体の前で持つ"}
A["arm_back"] = {**S0, **arms((60, 20, 0, -20, 0, 10)), "_desc": "腕を後ろへ 60°"}
A["twist"] = {**S0, **arms((-30, 25, 0, -60, 0, 10), (25, -25, 0, -60, 0, 10)), "W": 90.0, "H": (-60, 10), "_desc": "腰を左へ 90°、首を右へ 60°"}
A["look_up"] = {**S0, **arms(), "H": (45, -35), "_desc": "上を見る"}
A["look_down"] = {**S0, **arms(), "H": (-90, 45), "_desc": "下を見る・首ヨーの端"}

project.pose_ignore = [(k, k + s) for k in ("rs04", "rs03", "rs06", "rs02", "rs05") for s in ("_plug", "_out")] + [("sts3215", "sts_plug")]
# ねじ山がかみ合う相手
project.pose_ignore += [(n, k + s) for n in SETS for k in ("rs04", "rs03", "rs06", "rs02", "rs05") for s in ("", "_out")] + [("scr_frame", "frame2020"), ("scr_mount", "frame2020")]
