"""市販ハードウェアの寸法と外形モデル。

モーターは RobStride 公式の STEP（github.com/RobStride/Product_Information、2026-10/11 版）を計測した値。
モーター座標 M: +Z = 出力側、原点 = 固定側の前面の中心、+X = コネクタの基準方向（RS03/RS06 は ±Y がコネクタ）。
どの外形も M の XZ 面で左右対称なので、左右の脚・腕で同じ部品をそのまま使える
（RS04 のコネクタは、取付穴 2 つのちょうど間 = 穴から 18° の向きにある）。
出力フランジの穴はどの機種も「ピン 3 本（90°, 210°, 330°）＋その間にボルト」の並び。
"""
import math

import numpy as np
from dataclasses import dataclass, field

from kenzu import Ref

from .base import Sphere, box, build, bore, chamfer, cyl, fuse, pol, prism, project, Axis, Pos, Cylinder, octagon, mv, T, Rx, Ry, Rz


@dataclass(frozen=True)
class Motor:
    key: str
    R: float            # 胴の半径
    ear: float          # 耳を含む最大半径
    L: float            # 胴の長さ（前面から後ろ面まで）
    Rb: float           # 後ろの駆動基板ケースの半径
    Lb: float           # 後ろ面から後端（ねじ頭を含む）まで
    fr: float           # 出力フランジの半径
    fz: float           # 出力フランジの面の高さ（固定側の前面から）
    fix_r: float        # 前面のうち、これより外側が固定側（取付板の穴はこれより大きく）
    fix_z: float        # 固定側でいちばん前へ出ている所の高さ
    fl_d: float         # 出力フランジのボルト（M）
    fl_r: float         # 同 取付円の半径
    fl_a: tuple         # 同 角度
    fl_dep: float       # 同 ねじの深さ
    pin_d: float
    pin_r: float
    pin_out: float      # ピンの飛び出し（フランジ面から。0 なら穴だけ）
    f_d: float          # 固定側の前面のねじ（M）
    f_r: float
    f_a: tuple
    f_dep: float
    r_d: float          # 固定側の後ろ面のねじ
    r_r: float
    r_a: tuple
    r_dep: float
    r_skip: float       # 後ろ面からねじ山が始まるまで
    conn: tuple         # コネクタの角度（M 座標）
    conn_z: tuple       # コネクタの高さの範囲
    conn_r: float       # コネクタの口の半径位置
    conn_w: float       # コネクタの幅の半分
    mass: float         # g（2026-12 版の規格表）
    peak: float         # N·m
    rated: float
    stall: float        # 停動（止まったまま）で連続して出せるトルク
    rpm0: float         # 無負荷回転数 rpm @48V
    J: float            # 出力軸換算の慣性 kg·m²
    Kt: float           # N·m/Arms
    Rl: float           # 線間抵抗 Ω
    title: str = ""


def _a(a0, step, n, skip=()):
    return tuple(a0 + step * i for i in range(n) if round(a0 + step * i) % 360 not in skip)


FL9 = _a(0, 30, 12, (90, 210, 330))
FL6 = _a(0, 60, 6)
PINS = (90.0, 210.0, 330.0)

MOT = {
    "RS04": Motor("RS04", 60.0, 60.0, 39.0, 47.0, 13.2, 25.0, 0.5, 30.25, 0.0, 5, 18.0, FL9, 6.5, 6.0, 17.93, 3.0,
                  4, 53.0, _a(18, 36, 10), 5.0, 4, 53.0, _a(18, 36, 10), 6.0, 0.0,
                  (0.0, 180.0), (-51.0, -45.0), 42.2, 17.0, 1510, 120, 35, 28.5, 200, 0.040, 2.10, 0.16, "RobStride 04（120 N·m）"),
    "RS03": Motor("RS03", 47.0, 53.0, 39.5, 39.75, 14.6, 23.5, 2.5, 35.0, 2.5, 4, 15.18, FL6, 6.0, 4.0, 15.18, 0.0,
                  4, 49.0, _a(22.5, 45, 8), 8.0, 4, 49.0, (67.5, 112.5, 247.5, 292.5), 11.0, 2.5,
                  (90.0, 270.0), (-53.5, -46.5), 38.2, 13.0, 928, 60, 20, 13, 195, 0.020, 2.36, 0.39, "RobStride 03（60 N·m）"),
    "RS06": Motor("RS06", 41.0, 44.0, 33.0, 35.0, 16.0, 18.5, 1.5, 26.0, 1.5, 4, 12.0, FL6, 6.0, 4.0, 12.0, 0.0,
                  3, 41.0, _a(22.5, 45, 8), 8.5, 3, 41.0, (67.5, 112.5, 247.5, 292.5), 8.0, 2.0,
                  (90.0, 270.0), (-41.7, -36.0), 33.0, 9.0, 621, 36, 11, 8, 480, 0.012, 1.10, 0.23, "RobStride 06（36 N·m）"),
    "RS02": Motor("RS02", 39.25, 39.25, 28.0, 32.5, 13.5, 15.0, 4.0, 21.5, 3.5, 4, 12.0, FL6, 6.0, 4.0, 12.0, 0.0,
                  3, 36.5, (20, 60, 100, 140, 180, 220, 260, 300, 340), 8.0, 3, 36.5, (60, 100, 140, 220, 260, 300), 20.0, 1.5,
                  (0.0, 180.0), (-36.0, -31.0), 36.0, 9.0, 418, 17, 7, 6, 410, 0.0042, 1.22, 0.55, "RobStride 02（17 N·m）"),
    "RS05": Motor("RS05", 23.0, 23.0, 44.0, 23.0, 0.0, 15.0, 0.0, 18.3, 0.0, 4, 12.0, FL6, 3.5, 4.0, 9.5, 3.0,
                  3, 20.75, _a(22.5, 45, 8), 7.0, 3, 19.25, (37, 127, 217, 307), 9.0, 0.0,
                  (180.0,), (-39.5, -33.5), 23.0, 7.5, 243, 5.5, 1.8, 1.6, 480, 0.0007, 0.94, 2.72, "RobStride 05（5.5 N·m）"),
}
ROTOR_G = {"RS04": 110, "RS03": 70, "RS06": 45, "RS02": 35, "RS05": 18}       # 出力フランジ側として動く分（目安）
DARK = "#3d4249"
STEEL = "#c3c8ce"


# ------------------------------------------------------------ モーター
def stator_shape(k):
    m = MOT[k]
    zb = -m.L
    ze = zb - m.Lb
    if k == "RS05":
        s = cyl(m.R, "z", -m.L, 0) - cyl(m.fr + 0.6, "z", -1.5, 1)
        return s - box(-m.R - 1, -m.R + 1.5, -m.conn_w, m.conn_w, *m.conn_z)
    adds, cuts = [cyl(m.R, "z", zb, 0)], []
    if m.ear > m.R + 1:                                             # 取付の耳
        er = m.ear - m.f_r
        for a in m.f_a:
            x, y = pol(m.f_r, a)
            adds.append(cyl(er, "z", zb, 0, (x, y)))
    if k == "RS03":
        adds.append(box(40, 51, -9, 9, zb, 0))
    if k == "RS06":
        adds.append(box(-43.5, -36, -8, 8, zb, 0))
    rear = cyl(m.Rb, "z", ze, zb + 0.5)                              # 駆動基板のケース（コネクタの側は平ら）
    if k == "RS04":
        rear = rear & box(-42.2, 42.2, -47, 47, ze - 1, zb + 1)
        cuts.append(box(-48, -26, -7.4, 7.4, ze - 1, zb - 0.1))       # 付属ケーブル（310mm）が出る切り欠き
    elif k in ("RS03", "RS06"):
        rear = rear & box(-m.Rb, m.Rb, -m.conn_r, m.conn_r, ze - 1, zb + 1)
    elif k == "RS02":
        adds.append(box(-m.conn_r, m.conn_r, -8, 8, *m.conn_z))
    adds.append(rear)
    if m.fix_z > 0:
        r0 = {"RS03": 29.0, "RS06": 24.0, "RS02": 19.5}[k]
        adds.append(cyl(m.fix_r, "z", -1, m.fix_z))
        cuts.append(cyl(r0, "z", -4, m.fix_z + 1))
    else:
        cuts.append(cyl(m.fix_r, "z", -3, 1))
    heads = {"RS03": (3.5, 4.0, (22.5, 157.5, 202.5, 337.5)), "RS06": (2.75, 3.0, (22.5, 157.5, 202.5, 337.5)),
             "RS02": (2.8, 2.4, (20, 340, 180))}.get(k)
    if heads:                                                        # モーターを組んであるねじの頭
        for a in heads[2]:
            adds.append(cyl(heads[0], "z", zb - heads[1], zb + 1, pol(m.f_r, a)))
    return build(adds, cuts)


def rotor_shape(k):
    m = MOT[k]
    s = cyl(m.fr, "z", -1.4, m.fz)
    if m.pin_out > 0:
        s = fuse(s, *[cyl(m.pin_d / 2, "z", m.fz - 0.5, m.fz + m.pin_out, pol(m.pin_r, a)) for a in PINS])
    hl = [cyl(m.fl_d * 0.42, "z", m.fz - m.fl_dep if k != "RS05" else -1.2, m.fz + 1, pol(m.fl_r, a)) for a in m.fl_a]
    return s.cut(*hl)


def plug_shape(k, L=30.0):
    """コネクタを 1 つ差した状態（プラグ＋ケーブルの曲がり）に必要な空間。conn[0] の向き"""
    m = MOT[k]
    return mv(box(m.conn_r + 0.2, m.conn_r + L, -m.conn_w, m.conn_w, m.conn_z[0] - 0.5, m.conn_z[1] + 0.5), Rz(m.conn[0]))


# RobStride 公式の外形（STEP を STL にしたもの）の重ね方。データは配布できないので、各自で $KENZU_VENDOR/views/RS04.stl などに置く
# （無ければ照合を省く）。(中心のずれ x, y, 向き ±1, 固定側の回転°, 出力側の回転°, z のずれ)。穴の位置が 0.05 mm 以内で合うように合わせた値
REF_AL = {"RS04": (0, 0, 1, 105.0, 75.0, -25.0), "RS03": (0, 0, -1, 90.0, 0.0, 2.5), "RS06": (0, 0, -1, 0.0, 90.0, 0.0),
          "RS02": (54.08371308403, 40.16359935279, -1, 13.9, 43.9, -23.5), "RS05": (0, 0, 1, 0.0, 60.0, -30.5)}
project.ref_against = ("brg", "frame", "ankle_rod")         # 印刷部品のほか、軸受・フレーム・足首のロッドとも照合する


def vendor_ref(k, rotor):
    cx, cy, s, phi, phi_r, sh = REF_AL[k]
    X = T(-cx, -cy, 0)
    if s < 0:
        X = Rx(180) @ X
    fr = MOT[k].fr

    def out_side(c, fr=fr):                                  # 回る出力フランジ（半径 fr の内側で、取付面より前）
        return (np.hypot(c[:, 0], c[:, 1]) < fr + 0.4) & (c[:, 2] > -1.4)
    def stator(c, f=out_side, L=MOT[k].L, k=k):
        keep = ~f(c)
        if k == "RS04":                                          # 付属ケーブル（310 mm）の根元は曲がるので照合しない
            keep &= ~((c[:, 0] < -26) & (np.abs(c[:, 1]) < 9) & (c[:, 2] < -L + 0.5))
        return keep
    return Ref(f"$KENZU_VENDOR/views/{k}.stl", M=Rz(phi_r if rotor else phi) @ T(0, 0, sh) @ X,
               keep=out_side if rotor else stator, tol=0.06, points=20000 if rotor else 60000)


for _k, _m in MOT.items():
    _q = {"RS04": 6, "RS03": 5, "RS06": 4, "RS02": 6, "RS05": 2}[_k]
    project.part(_k.lower(), kind="purchased", mass_g=_m.mass - ROTOR_G[_k], color=DARK, qty=_q, desc=_m.title + " 固定側",
                 ref=vendor_ref(_k, False))(lambda p, k=_k: stator_shape(k))
    project.part(_k.lower() + "_out", kind="purchased", mass_g=ROTOR_G[_k], color=STEEL, qty=0, desc=_m.title + " 出力フランジ",
                 ref=vendor_ref(_k, True))(lambda p, k=_k: rotor_shape(k))
    project.part(_k.lower() + "_plug", kind="zone", color="#ff9900", qty=0, desc=f"{_k} のコネクタとケーブルの空間")(lambda p, k=_k: plug_shape(k))


# ------------------------------------------------------------ 軸受・リンク部品
BRG = {"6812": (60.0, 78.0, 10.0, 104.0), "6806": (30.0, 42.0, 7.0, 26.0), "6804": (20.0, 32.0, 7.0, 19.0), "6001": (12.0, 28.0, 8.0, 21.0)}   # 内径, 外径, 幅, 質量


def bearing_shape(k):
    d, D, w, _ = BRG[k]
    s = cyl(D / 2, "z", 0, w) - cyl(d / 2, "z", -1, w + 1)
    g = (D - d) / 2
    ring = cyl(D / 2 - g * 0.28, "z", w - 0.5, w + 1) - cyl(d / 2 + g * 0.28, "z", w - 1, w + 2)
    ring2 = cyl(D / 2 - g * 0.28, "z", -1, 0.5) - cyl(d / 2 + g * 0.28, "z", -2, 1)
    return s - ring - ring2


for _k, (_d, _D, _w, _g) in BRG.items():
    _q = {"6812": 3, "6806": 5, "6804": 6, "6001": 4}[_k]
    project.part(f"brg{_k}", kind="purchased", mass_g=_g, color="#aeb4bb", qty=_q, desc=f"深溝玉軸受 {_k}ZZ（{_d:.0f}×{_D:.0f}×{_w:.0f}）")(lambda p, k=_k: bearing_shape(k))


def eye(c=(0, 0), z0=0.0, up=1, L=36.0):
    """めねじロッドエンド PHS8（球の穴 Φ8、幅 12、外径 24、中心からねじ側の端まで 36）。局所: 軸 y、中心 (c, z0)、ねじ側 = up·z"""
    s = cyl(12.0, "y", -4.5, 4.5, (c[0], z0))
    s = fuse(s, cyl(8.0, "y", -6.0, 6.0, (c[0], z0)), cyl(7.5, "z", *sorted((z0 + up * 9, z0 + up * L)), (c[0], 0)))
    return s - cyl(4.0, "y", -7, 7, (c[0], z0))


@project.part(kind="purchased", mass_g=145.0, color="#9aa3ad", qty=2, desc="足首のロッド（めねじロッドエンド PHS8 ×2 ＋ M8 寸切り・ナット ×2）。局所: 上の目の中心が原点、−z へ伸びる")
def ankle_rod(p):
    L = p.rod_len
    s = fuse(eye(z0=0, up=-1), eye(z0=-L, up=1), cyl(4.0, "z", -L + 20, -20), *[cyl(7.0, "z", a, b) for a, b in ((-42.5, -36), (-L + 36, -L + 42.5))])
    # 目を止める M8 ボルト（脚の内側 = −y に座金 2 枚。外側は、上 = ナット、下 = ボルトの頭）
    for z in (0.0, -L):
        s = fuse(s, cyl(3.95, "y", -9.1, 7.6, (0, z)), cyl(8.0, "y", -9.1, -5.9, (0, z)), cyl(8.0, "y", 5.9, 7.6, (0, z)), cyl(7.4, "y", 7.5, 14.5, (0, z)))
    return s


# ------------------------------------------------------------ 電源・電装
@project.part(kind="purchased", mass_g=1186.0, color="#2f6fb0", qty=2, desc="LiPo 6S 22.2V 8000mAh（170×61×58。2 本直列で 44.4V）。局所: 中心が原点、長手 = z")
def battery(p):
    s = box(-29, 29, -30.5, 30.5, -85, 85)
    return s


@project.part(kind="purchased", mass_g=165.0, color="#23262b", desc="RobStride 電源基板（90×110、M3 ×4 = 80×100、4 系統 20A＋12/24/5V・非常停止・回生の放電）。局所: 基板の裏面 z=0、長手 = x")
def power_board(p):
    s = box(-55, 55, -45, 45, 0, 1.6)
    cap = [cyl(5.5, "z", 1, 14.5, (x, 22)) for x in (-38, -22, -6, 10)]
    con = [box(x - 5, x + 5, 34, 45.2, 1, 7) for x in (-36, -20, -4, 12)]
    inp = box(-46, -33, -45.2, -27, 1, 10)
    mod = box(-12, 20, -20, 12, 1, 10)
    term = box(-25, -10, -45.2, -33, 1, 12)
    out = [box(x - 6, x + 6, -45.2, -35, 1, 9) for x in (0, 16, 31)]
    return build([s, inp, mod, term] + cap + con + out, [cyl(1.75, "z", -1, 3, (sx * 50, sy * 40)) for sx in (-1, 1) for sy in (-1, 1)])


@project.part(kind="purchased", mass_g=28.0, color="#1f5fae", desc="RobStride USB-CAN ハブ（5 系統、65×55、穴 57×43）。局所: 基板の裏面 z=0")
def can_hub(p):
    s = box(-32.5, 32.5, -27.5, 27.5, 0, 1.6)
    con = [box(-24.8 + 10 * i, -15.4 + 10 * i, -28.6, -18.5, 1, 9.7) for i in range(5)]
    usb = box(-17, -8, 20, 28, 1, 5)
    return build([s, usb, box(5, 13, 6, 14, 1, 3)] + con, [cyl(1.6, "z", -1, 3, (sx * 28.5, sy * 21.5)) for sx in (-1, 1) for sy in (-1, 1)])


@project.part(kind="purchased", mass_g=260.0, color="#3f7f4f", desc="Jetson Orin Nano Super 開発者キット（103×90.5×34.8）。局所: 底面 z=0、長手 = x")
def jetson(p):
    board = box(-51.5, 51.5, -39.5, 39.5, 6, 8)
    sink = box(-35, 35, -25, 32, 9, 34.8)
    fins = [box(-36, 36, -24 + 6.2 * i, -21.4 + 6.2 * i, 22, 36) for i in range(9)]
    io = [box(-46, -30, 37, 51, 8, 24), box(-28, -13, 37, 51, 8, 24), box(-11, 5, 37, 51, 8, 22), box(8, 22, 37, 50, 8, 14), box(30, 42, 37, 51, 8, 19)]
    feet = [cyl(3.5, "z", 0, 7, (sx * 46, sy * 34)) for sx in (-1, 1) for sy in (-1, 1)]
    return build([board, sink] + io + feet, fins)


@project.part(kind="purchased", mass_g=300.0, color="#8d949c", desc="DC-DC 48V→12V 20A（74×74×32、防水アルミケース）。局所: 底面 z=0")
def dcdc(p):
    s = box(-30, 30, -37, 37, 0, 32)
    ears = box(-37, 37, -37, 37, 0, 4)
    fins = [box(-24 + 8 * i, -20 + 8 * i, -38, 38, 25, 33) for i in range(6)]
    return build([s, ears], fins + [cyl(2.2, "z", -1, 5, (sx * 33.5, sy * 26)) for sx in (-1, 1) for sy in (-1, 1)])


@project.part(kind="purchased", mass_g=3.0, color="#c0392b", desc="IMU BNO085 ボード（25.4×22.9、M2.5 ×4 = 20.3×17.8）。局所: 底面 z=0")
def imu(p):
    return box(-11.4, 11.4, -12.7, 12.7, 0, 4.6).cut(*[cyl(1.3, "z", -1, 6, (sx * 8.89, sy * 10.16)) for sx in (-1, 1) for sy in (-1, 1)])


@project.part(kind="purchased", mass_g=16.0, color="#7a3fb0", desc="Waveshare バスサーボドライバ（42×33、M2.5 ×4 = 37×28）。局所: 基板の裏面 z=0、長手 = x")
def servo_drv(p):
    b = box(-21, 21, -16.5, 16.5, 0, 1.6).cut(*[cyl(1.3, "z", -1, 3, (sx * 18.5, sy * 14.0)) for sx in (-1, 1) for sy in (-1, 1)])
    return fuse(b, box(-14.5, 21, -9.5, 9.5, 1.5, 12.0))


@project.part(kind="purchased", mass_g=72.0, color="#d9dde2", desc="RealSense D435i（90×25×25、背面 M3 ×2 = 45 間隔）。局所: レンズ面 x=0 が前、後ろへ 25")
def d435i(p):
    s = box(-25, 0, -32.5, 32.5, -12.5, 12.5)
    s = fuse(s, cyl(12.5, "x", -25, 0, (32.5, 0)), cyl(12.5, "x", -25, 0, (-32.5, 0)))
    lens = [cyl(4.2, "x", -1.2, 1, (y, 0)) for y in (-32.5, -10, 17.5)] + [cyl(3.0, "x", -1.2, 1, (32.5, 0))]
    return s.cut(*lens)


@project.part(kind="purchased", mass_g=35.0, color="#c62828", desc="非常停止ボタン（Φ16 取付穴、Φ27 きのこ形）。局所: パネル面 x=0、外 = −x")
def estop(p):
    return fuse(cyl(13.5, "x", -22, -10), cyl(9, "x", -11, 0), cyl(8.0, "x", -0.5, 30))


def ext2020(L):
    """アルミフレーム 2020（溝幅 6）。局所: 中心が軸、z = 0..L"""
    s = box(-10, 10, -10, 10, 0, L)
    cuts = []
    for a in (0, 90, 180, 270):
        g = prism([(10.1, 3.1), (8.2, 3.1), (8.2, 5.6), (6.4, 5.6), (3.9, 3.1), (3.9, -3.1), (6.4, -5.6), (8.2, -5.6), (8.2, -3.1), (10.1, -3.1)], "z", -1, L + 1)
        cuts.append(mv(g, Rz(a)))
    return s.cut(cyl(2.1, "z", -1, L + 1), *cuts)


# ------------------------------------------------------------ サーボ STS3215（4 脚ロボットのプロジェクトと同じ寸法。Waveshare 公式 STEP）
SV = dict(free=10.11, dead=35.11, hy=12.36, hz=16.6, horn=18.63, pcd=4.95, scr_drv=29.0, scr_idl=32.75, scr_y=10.25, bump=(19.3, 29.75, 9.25, 18.48))


@project.part(kind="purchased", mass_g=55.0, color="#33373d", qty=4, desc="STS3215 12V（首 2・グリッパ 2）。局所 J: +Z = 駆動側ホーン、+X = 軸に近い端")
def sts3215(p):
    v = SV
    body = box(-v["dead"], v["free"], -v["hy"], v["hy"], -v["hz"], v["hz"])
    body = chamfer(body.edges().filter_by(Axis.Z).filter_by_position(Axis.X, v["free"] - 0.1, v["free"] + 0.1), 2.7)
    d0, d1, hy, hz = v["bump"]
    return fuse(body, cyl(9.6, "z", v["hz"] - 0.01, v["horn"]), cyl(2.6, "z", v["horn"], v["horn"] + 1.5), cyl(9.6, "z", -v["horn"], -v["hz"] + 0.01),
                cyl(3.0, "z", -v["horn"] - 0.55, -v["horn"] + 0.01), box(-d1, -d0, -hy, hy, -hz, -v["hz"] + 0.01))


@project.part(kind="zone", color="#ff3030", qty=0, desc="STS3215 の底面コネクタと配線の空間")
def sts_plug(p):
    return box(-17.0, -11.2, -9.6, 9.6, -27.0, -SV["hz"] - 0.05)
