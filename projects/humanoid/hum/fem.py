"""主な印刷部品の荷重の場合（kenzu の有限要素法で解く: python -m kenzu fem projects/humanoid/project.py）

- 荷重はモーターのピークトルクと、片脚にかかる体重の 1.5 倍（525 N）。実際の歩行の最大はこの半分くらい（tools/sim_check.py）
- 材料は PAHT-CF（Bambu Lab）の吸湿時: 曲げ弾性率は XY 4230 / Z 1820 MPa の間をとって 3200 MPa、曲げ強さは層間 49 / 面内 115 MPa
"""
import numpy as np

from .base import project

project.fem_material = dict(E=3200.0, nu=0.35, s_layer=49.0, s_plane=115.0, shear=0.6)
project.fem_min_sf = 2.0


@project.fem_cases
def cases(p):
    """部品 → (つながる金属の塊を作る関数, [(状況, 固定する節点, [(荷重の節点, 力 N, モーメント N·m, 作用点)])])。座標は部品のもの。
    節点を選ぶ関数の引数は (節点の座標, 金属の塊の節点か)"""
    from .base import T, cyl, fuse, mv, pol
    from .hw import MOT
    from .kit import K02, K04, K06
    from . import arm, leg, torso
    W = 525.0                                                         # 体重の 1.5 倍
    r = lambda a, b: np.hypot(a, b)
    R = lambda lo, hi, v: (v > lo) & (v < hi)
    X4, X6, X2 = K04.x0, K06.x0, K02.x0

    def rear(k, M, gap=3.0):
        """後ろ面で止めたモーターの本体（胴は受け板に触れないよう細めにし、ボルトの輪だけでつながる）"""
        m = MOT[k]
        w = 5.0 if k != "RS03" else None
        s_ = [cyl(m.R - gap, "z", -m.L + 2.4, -0.2)]
        if w:
            s_.append(cyl(m.r_r + w, "z", -m.L - 0.2, -m.L + 2.6) - cyl(m.r_r - w, "z", -m.L - 1, -m.L + 3))
        else:
            s_ += [cyl(5.0, "z", -m.L - 0.2, -m.L + 2.6, pol(m.r_r, a)) for a in m.r_a]
        return mv(fuse(*s_), M)

    def both(k, M):
        """両持ちの U に入るモーター: 前 = 出力フランジ、後ろ = 軸受ピン（細い首でつなぎ、曲げは伝えない）"""
        m = MOT[k.mot]
        return mv(fuse(cyl(m.fr - 0.8, "z", m.fz - 3.0, m.fz + 0.2), cyl(m.R - 22, "z", -m.L - 8, m.fz - 2.5), cyl(5.0, "z", k.z_arm - 1, -m.L - 7), cyl({"6806": 18.2, "6804": 13.2}[k.brg], "z", k.z_back + 0.3, k.z_arm - 0.3)), M)
    metal = lambda N, m: m
    C = {}
    yf = leg.pel_front(p) + 0.5 - p.hip_y
    C["hip_bracket"] = (lambda: [rear("RS04", leg.M_hip_roll(p))],
                        [(nm, lambda N, m: (abs(N[:, 1] - yf) < 1.2) & (r(N[:, 0], N[:, 2]) < 24), [(metal, F, M, (0, 0, 0))]) for nm, F, M in (("股ピッチ 120 N·m", (0, 0, 0), (0, 120, 0)), ("股ロール 120 N·m ＋ 体重 1.5 倍", (0, 0, W), (120, 0, 0)))])
    TY = leg.TO_YM
    C["yoke_leg"] = (lambda: [both(K04, T(X4, 0, 0) @ TY)],
                     [(nm, lambda N, m: N[:, 2] < -K04.Rout + 1.2, [(lambda N, m: m & R(X4 - 45, X4 - 5, N[:, 0]), F, M, (0, 0, 0))]) for nm, F, M in
                      (("ひざ・股ロール 120 N·m ＋ 体重 1.5 倍", (0, 0, -W), (120, 0, 0)), ("横曲げ 60 N·m ＋ 体重 1.5 倍", (0, 0, -W), (0, 60, 0)))])
    zk = -p.L_thigh
    ins = lambda N, m: (N[:, 2] > -p.th_split + 4) & ~m
    C["thigh_lower"] = (lambda: [rear("RS04", leg.M_knee(p))], [(nm, ins, [(metal, (0, 0, W), M, (0, 0, zk))]) for nm, M in (("ひざ 120 N·m ＋ 体重 1.5 倍", (0, 120, 0)), ("横曲げ 60 N·m ＋ 体重 1.5 倍", (60, 0, 0)))])
    ze = leg.z_yaw_ear(p)
    ear = lambda N, m: (N[:, 2] > ze - 1) & (N[:, 2] < ze + 8)
    bot = lambda N, m: N[:, 2] < -p.th_split + 26
    C["thigh_upper"] = (None, [("曲げ 120 N·m ＋ 体重 1.5 倍", ear, [(bot, (0, 0, W), (0, 120, 0), (0, 0, -p.th_split))]), ("ねじり 60 N·m ＋ 横曲げ 60 N·m", ear, [(bot, (0, 0, W), (60, 0, 60), (0, 0, -p.th_split))])])
    top = lambda N, m: (N[:, 2] > -K04.Rout - 1.2)
    sb = lambda N, m: N[:, 2] < -p.sh_split + 30
    C["shank_upper"] = (lambda: [rear("RS03", leg.M_ankle(p))], [("ひざ 120 N·m（足首に前後 353 N）＋ 体重 1.5 倍", top, [(sb, (353, 0, W), (0, 0, 0), (0, 0, -p.L_shank))]), ("横曲げ 40 N·m ＋ ねじり 40 N·m", top, [(sb, (0, 0, W), (40, 0, 40), (0, 0, -p.sh_split))])])
    zr = -p.ank_d
    pl = lambda N, m: ((r(N[:, 0], N[:, 2]) < 7.6) & (abs(N[:, 1]) < 19)) | ((r(N[:, 0] - p.crank, N[:, 2]) < 8) & (N[:, 1] > 30))
    C["ankle_block"] = (lambda: [rear("RS02", leg.M_aroll(p), 4.0)], [("足首ピッチ 60 N·m ＋ 体重 1.5 倍", pl, [(metal, (0, 0, W), (0, 60, 0), (0, 0, 0))]), ("足首ロール 17 N·m ＋ 体重 1.5 倍", pl, [(metal, (0, 0, W), (17, 0, 0), (0, 0, zr))])])
    sol = -p.ank_h + p.sole_t
    mb = lambda N, m: m & R(X2 - 30, X2 - 4, N[:, 0])
    C["foot"] = (lambda: [both(K02, T(X2, 0, 0) @ TY)], [("つま先立ち（先端 25 mm に体重 1.5 倍）", mb, [(lambda N, m: (N[:, 2] < sol + 1) & (N[:, 0] > p.foot_front - 45), (0, 0, W), (0, 0, 0), (p.foot_front - 25, 0, sol))]),
                                                         ("足の外の縁で立つ（体重 1.5 倍）", mb, [(lambda N, m: (N[:, 2] < sol + 1) & (N[:, 1] > p.foot_w / 2 - 14), (0, 0, W), (0, 0, 0), (30, p.foot_w / 2 - 8, sol))])])
    yo = leg.pel_front(p)
    MP = leg.M_hip_pitch(p)
    C["pelvis_half"] = (lambda: [mv(fuse(cyl(56.0, "z", -36.0, -2.4), cyl(58.0, "z", -2.6, 0.2) - cyl(47.5, "z", -3, 1)), MP)],
                        [("股ピッチ 120 N·m", lambda N, m: N[:, 1] < 1.2, [(metal, (0, 0, 0), (0, 120, 0), (0, 0, 0))]), ("片足立ち（横曲げ 100 N·m ＋ 体重 1.5 倍）", lambda N, m: N[:, 1] < 1.2, [(metal, (0, 0, W), (100, 0, 0), (0, yo, 0))])])
    yfs = p.sh_yf + MOT["RS06"].fz - p.arm_y
    C["shoulder_bracket"] = (lambda: [rear("RS06", arm.M_sh_roll(p))], [(nm, lambda N, m: (abs(N[:, 1] - yfs) < 1.2) & (r(N[:, 0], N[:, 2]) < 18.5), [(metal, F, M, (0, 0, 0))]) for nm, F, M in (("肩ピッチ 36 N·m", (0, 0, -60), (0, 36, 0)), ("肩ロール 36 N·m", (0, 0, -60), (36, 0, 0)))])
    zu = -p.L_uarm
    C["uarm_lower"] = (lambda: [rear("RS02", arm.M_elbow(p), 4.0)], [("ひじ 17 N·m ＋ 肩の曲げ 30 N·m", lambda N, m: (N[:, 2] > -p.ua_split + 4) & ~m, [(metal, (0, 0, -60), (20, 30, 0), (0, 0, zu))])])
    z0, z1 = torso.z_base(p)
    C["torso_base"] = (None, [("前後の曲げ 120 N·m ＋ 上体の重さ 2 倍", lambda N, m: (N[:, 2] < z0 + 1.2) & (r(N[:, 0], N[:, 1]) < 30),
                               [(lambda N, m: (N[:, 2] > z1 - 1.2) & (abs(abs(N[:, 0]) - p.ext_x) < 10) & (abs(abs(N[:, 1]) - p.ext_y) < 10), (0, 0, -330), (0, 120, 0), (0, 0, z1))])])
    zc = leg.z_waist_ear(p)
    C["waist_can"] = (None, [("前後の曲げ 120 N·m ＋ ねじり 60 N·m", lambda N, m: N[:, 2] < leg.PEL_Z + 1.2, [(lambda N, m: (N[:, 2] > zc - 1) & (N[:, 2] < zc + 8), (0, 0, -330), (0, 120, 60), (0, 0, zc))])])
    return C
