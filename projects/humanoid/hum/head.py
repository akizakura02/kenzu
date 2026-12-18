"""首（ヨー・ピッチ、STS3215 ×2）と頭（RealSense D435i）。

  N1 首ヨー … 原点 = 首の台の上面・首の軸。  N2 首ピッチ … 原点 = ピッチ軸
"""
from .base import *                     # noqa: F401,F403
from .base import math, np
from .hw import BRG, SV
from .kit import nut
from .leg import GRAY, ORANGE, STRUCT
from .torso import COVER, LIGHT, M_neck_yaw, z_top

G = "首・頭"
project.param("neck_h", 60.0, "首ピッチ軸の高さ（首の台の上面から）", group=G)
project.param("head_top", 183.0, "頭のてっぺん（首ピッチ軸から）", group=G)
project.param("cam_z", 100.0, "カメラの中心の高さ（首ピッチ軸から）", group=G)


def M_neck_pitch(p):    # N1: サーボ J 座標。軸 = y（駆動側 = 右）、自由側 = 前
    return frame((0, 0, p.neck_h), (1, 0, 0), (0, 0, 1), (0, -1, 0))


@project.part(color=ORANGE, qty=1, desc="首の柱（首ヨーのホーンに付き、首ピッチのサーボを前から差し込む）", **STRUCT)
def neck_post(p):
    v = SV
    zh = -(3.0 + 7.2 + 2.2)                                        # ホーンの面
    c = 0.2
    za = p.neck_h
    hy, hz = v["hy"] + c, v["hz"] + c
    zf = za - hy - 4.5                                             # サーボの袋の床の下面
    A = [cyl(15.0 - p.fit_i, "z", zh, 2.0), Pos(0, 0, 1.0 + 4.5) * Cone(14.9, 23.9, 9.0), prism(octagon(24.0), "z", 9.9, zf + 1)]
    xb, xf = -v["dead"] - c - 4.0, -17.6
    yb = hz + 4.0
    A.append(frustum(octagon(24.0, -22.5), zf - 16.0, rect_c2(xb, 24.0, -yb, yb, 8.0), zf + 0.01))
    A.append(box(xb, xf, -yb, yb, zf, za + hy + 4.0))
    A.append(box(xb, 12.5, -9.0, 9.0, zf, za - hy))
    cuts = [box(-v["dead"] - c, 60, -hz, hz, za - hy, za + hy)]
    d0, d1, bh, bz = v["bump"]
    cuts.append(box(-d1 - c, 30, hz - 0.5, bz + c, za - bh - c, za + bh + c))      # 補助側（左）の出っ張り
    for s in (-1, 1):
        for q in (-1, 1):
            x = -(v["scr_drv"] if s < 0 else v["scr_idl"])
            cuts.append(cyl(1.1, "y", *sorted((s * (hz - 1), s * (yb + 1))), (x, za + q * v["scr_y"])))
    for qx in (-1, 1):                                             # ホーンへ M3×6 ×4（上から長いドライバで）
        for qy in (-1, 1):
            cuts += [cyl(1.7, "z", zh - 1, zh + 6, (qx * v["pcd"], qy * v["pcd"])), cyl(3.2, "z", zh + 4.0, za, (qx * v["pcd"], qy * v["pcd"]))]
    cuts.append(cyl(3.6, "z", zh - 1, zh + 3.0))
    # ホーンの前（頭の腕が回る）を空ける
    cuts.append(box(-17.6, 60, -40, -9.2, za - hy - 2.0, za + 40))
    cuts.append(box(-17.6, 60, 9.2, 40, za - hy - 2.0, za + 40))
    return build(A, cuts)


HX0, HX1, HY = -76.0, 80.0, 72.0
HT = 2.4                                                           # 外装の肉厚
HF_Z0, HF_Z1 = 22.5, 27.5                                           # 頭のフレームの板の高さ
CAM_X = 79.0                                                       # カメラのレンズ面（外装の前の面から 1mm 奥）
HS = [(30.0, 43.0), (30.0, -43.0), (-24.0, 43.0), (-24.0, -43.0)]      # 外装を下から止める M3 の位置


def hsec(x0, x1, y, cf, cb):
    """頭の水平断面（前の角 cf、後ろの角 cb を 45° で落とした長方形）。反時計回り"""
    return [(x1, -y + cf), (x1, y - cf), (x1 - cf, y), (x0 + cb, y), (x0, y - cb), (x0, -y + cb), (x0 + cb, -y), (x1 - cf, -y)]


def head_solid(p, d=0.0, open_bottom=False):
    """頭の外形を内側へ d だけ縮めた立体"""
    t = p.head_top
    S = [(12.0, hsec(-52, 58, 48, 14, 16)), (46.0, hsec(HX0, HX1, HY, 16, 26)), (t - 42.0, hsec(HX0, HX1, HY, 16, 26)), (t, hsec(-44, 46, 42, 12, 18))]
    S = [(z, inset(P, d) if d else P) for z, P in S]
    s = stack(S)
    if d:
        s = s & box(-200, 200, -200, 200, 12.0, t - d)
    if open_bottom:
        s = fuse(s, prism(S[0][1], "z", 5.0, 12.5))
    return s


def visor_poly(z, g=0.0):
    """目の窓（y, z）。下の辺は 45° で狭める（さかさまに印刷するとき、橋渡しが 38mm で済む）。g = 内側へ縮める量"""
    P = [(-19, z - 34), (19, z - 34), (50, z - 3), (50, z + 18), (-50, z + 18), (-50, z - 3)]
    return inset(P, g) if g else P


def cam_hole(p, g, x0, x1):
    """カメラの胴（90×25 の長円）より g だけ大きい穴"""
    r = 12.5 + g
    return fuse(box(x0, x1, -32.5, 32.5, p.cam_z - r, p.cam_z + r), cyl(r, "x", x0, x1, (32.5, p.cam_z)), cyl(r, "x", x0, x1, (-32.5, p.cam_z)))


@project.part(color=GRAY, qty=1, print_rotation=(0, 90, 0), desc="頭のフレーム（首ピッチのホーン両面に付き、カメラと外装を支える）", **STRUCT)
def head_frame(p):
    """N2 座標。カメラの取付面（前）をベッドにして印刷"""
    v = SV
    yi = v["horn"] + 0.2
    yo = yi + 4.0
    z0, z1 = HF_Z0, HF_Z1
    xc = CAM_X - 25.0                                              # カメラの背面
    plate = [(xc, -38), (xc, 38), (xc - 12, 50), (-28, 50), (-34, 44), (-34, -44), (-28, -50), (xc - 12, -50)]
    A = [prism(plate, "z", z0, z1), box(xc - 4.0, xc, -38, 38, z0, p.cam_z + 12.0)]
    for s in (-1, 1):
        # ホーンの腕。前の辺は 45°（印刷で下になる側）
        # 後ろと下は、軸から 11mm の丸みに収める（首を振ったとき、サーボのプラグと首の柱をよける）
        A.append(prism([(4.4, -10.1), (4.4 + 10.1 + z0 + 0.5, z0 + 0.5), (-2.0, z0 + 0.5), (-2.0, 10.8), (-7.7, 7.8), (-10.6, 2.8), (-10.6, -2.8), (-7.7, -7.8), (-3.0, -10.6)],
                       "y", *sorted((s * yi, s * yo))))
        A.append(prism([(xc - 3.9, z1 - 0.1), (xc - 3.9, p.cam_z + 6), (-8, z1 - 0.1)], "y", *sorted((s * 34.0, s * 38.0))))      # カメラの板のひれ
    cuts = []
    for s in (-1, 1):
        for qx in (-1, 1):
            for qz in (-1, 1):
                cuts.append(cyl(1.7, "y", *sorted((s * (yi - 1), s * (yo + 1))), (qx * v["pcd"], qz * v["pcd"])))
        cuts.append(bore(3.6, "y", *sorted((s * (yi - 1), s * (yo + 1))), (0, 0), "-x"))
        cuts += [cyl(1.7, "x", xc - 6, xc + 1, (s * 22.5, p.cam_z)), cyl(3.4, "x", xc - 6, xc - 3.0, (s * 22.5, p.cam_z))]      # D435i の背面 M3×6
    cuts.append(prism([(-18, 46), (18, 46), (18, 74), (8, 84), (-8, 84), (-18, 74)], "x", xc - 6, xc + 1))      # 肉抜き
    cuts.append(prism([(26, -9), (26, 9), (20, 15), (4, 15), (-5, 24.5), (-60, 24.5), (-60, -24.5), (-5, -24.5), (4, -15), (20, -15)], "z", z0 - 1, z1 + 1))      # 首の柱の上端が入る切り欠き（上を向くとき）と、USB ケーブルの通り道
    for x, y in HS:
        cuts.append(cyl(1.7, "z", z0 - 1, z1 + 1, (x, y)))
    return build(A, cuts)


def ledge(p, x, y):
    """外装の内側の足（頭のフレームの板に載せ、下から M3 で止める）。上は 45° で壁へ"""
    s = 1 if y > 0 else -1
    z = HF_Z1 + 0.2
    w = 5.0
    yi = abs(y) - 5.0
    return prism([(s * yi, z), (s * 75, z), (s * 75, z + 8 + 75 - yi), (s * yi, z + 8)], "x", x - w, x + w)


def head_half(p, side):
    """side = +1 前、−1 後ろ"""
    full = head_solid(p)
    cav = head_solid(p, HT, True)
    half = box(*sorted((0.15 * side, 200 * side)), -200, 200, 0, 300)
    shell = (full - cav) & half
    L = [ledge(p, x, y) for x, y in HS if x * side > 0]
    feet = [q & head_solid(p, HT - 0.3) for q in L]
    return fuse(shell, *feet), [cyl(1.25, "z", HF_Z1 - 1, HF_Z1 + 11, c) for c in HS if c[0] * side > 0]


@project.part(color=LIGHT, qty=1, print_rotation=(180, 0, 0), desc="頭の外装・前（顔。下から M3 ×2）", **COVER)
def head_front(p):
    s, cuts = head_half(p, 1)
    cuts.append(prism(visor_poly(p.cam_z), "x", 60, 100))
    return s.cut(*cuts).clean()


@project.part(color=LIGHT, qty=1, print_rotation=(180, 0, 0), desc="頭の外装・後ろ（排気口つき。下から M3 ×2）", **COVER)
def head_back(p):
    s, cuts = head_half(p, -1)
    g, t = 0.25, 1.4                                               # 前の外装の内側へ 5mm 入るさね（側面だけ）
    ring = (head_solid(p, HT + g) - head_solid(p, HT + g + t)) & box(-6, 5, -100, 100, 40, p.head_top - 44)
    root = (head_solid(p, HT - 0.2) - head_solid(p, HT + g + t)) & box(-6, -0.15, -100, 100, 40, p.head_top - 44)
    zt = p.head_top - 44
    s = fuse(s, fuse(ring, root) - box(-10, 10, -60, 60, 0, 300) - prism([(-0.15, zt + 0.01), (6, zt + 0.01), (6, zt - 6.2)], "y", -100, 100))      # 始まりを 45° に
    for y in (-30, -18, -6, 6, 18, 30):                            # 排気（後ろの面。さかさまに印刷するので下向きの山形）
        cuts.append(prism([(y - 2.5, 128), (y + 2.5, 128), (y + 2.5, 92.5), (y, 90), (y - 2.5, 92.5)], "x", -100, -60))
    return s.cut(*cuts).clean()


@project.part(color="#15181c", qty=1, print_rotation=(0, 90, 0), desc="目のパネル（外装の窓の裏に貼る。カメラの胴が通る穴）", material="ASA", density=1.07)
def visor(p):
    x1 = HX1 - HT - 0.1
    s = prism(visor_poly(p.cam_z, -3.6), "x", x1 - 2.4, x1)
    return (s - cam_hole(p, 0.4, x1 - 5, x1 + 2)).clean()


# ------------------------------------------------------------ 配置
HEAD_J = ("neck_yaw", "neck_pitch")


def head_frames(p, q):
    """q = (首ヨー, 首ピッチ) [度]。胴体座標"""
    N0 = T(p.neck_x, 0, z_top(p)[1])
    N1 = N0 @ Rz(q[0])
    N2 = N1 @ T(0, 0, p.neck_h) @ Ry(q[1])
    return N0, N1, N2


def head_insts(p, q=(0, 0), base=np.eye(4), covers=True):
    I = np.eye(4)
    N0, N1, N2 = head_frames(p, q)
    out = [("neck_yaw_servo", "sts3215", M_neck_yaw(p), "torso"), ("neck_yaw_plug", "sts_plug", M_neck_yaw(p), "torso"),
           ("neck_brg", "brg6806", N0 @ T(0, 0, -7.1), "torso"),
           ("neck_post", "neck_post", N1, "neck"), ("neck_pitch_servo", "sts3215", N1 @ M_neck_pitch(p), "neck"), ("neck_pitch_plug", "sts_plug", N1 @ M_neck_pitch(p), "neck"),
           ("head_frame", "head_frame", N2, "head"), ("camera", "d435i", N2 @ T(CAM_X, 0, p.cam_z), "head")]
    if covers:
        out += [(n, n, N2, "head") for n in ("head_front", "head_back", "visor")]
    return [Inst(n, pt, base @ M, lk) for n, pt, M, lk in out]
