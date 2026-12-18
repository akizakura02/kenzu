"""骨盤と脚（左脚の座標で作り、右脚は左右反転）。

リンク座標（全関節 0 のとき、すべて 前 = x、左 = y、上 = z）
  L1 股ピッチ … 原点 = 股の中心（ピッチ・ロール・ヨーの 3 軸が 1 点で交わる）
  L2 股ロール / L3 股ヨー（太もも） … 原点 = 股の中心
  L4 すね     … 原点 = ひざの軸
  L5 足首ピッチ … 原点 = 足首ピッチ軸
  L6 足       … 原点 = 足首ロール軸（ピッチ軸の真下 ank_d）
"""
from .base import *                     # noqa: F401,F403
from .base import K8, math, np
from .hw import BRG, MOT, PINS
from .kit import (BHEAD, CAP_B, CLR, HEAD, K02, K04, NUT, flange_cuts, head_relief, nut, pivot, plate_cuts, rear_holes, yoke)

G = "骨格（脚）"
project.param("hip_y", 136.0, "股の中心の左右位置 ±（骨盤の側板とロールモーターの間に腕の厚み 11mm をとる）", group=G)
project.param("L_thigh", 375.0, "太ももの長さ（股の中心→ひざの軸）", group=G)
project.param("L_shank", 340.0, "すねの長さ（ひざの軸→足首ピッチ軸）", group=G)
project.param("ank_d", 52.0, "足首ピッチ軸→ロール軸の距離（ロールモーターの真上にピッチ軸を通す）", group=G)
project.param("ank_h", 55.0, "足首ロール軸の高さ（床から。靴底ゴムを含む）", group=G)
project.param("sole_t", 5.0, "靴底ゴムシートの厚み", group=G)
project.param("foot_front", 150.0, "足首の中心からつま先まで", group=G)
project.param("foot_back", 72.0, "足首の中心からかかとまで", group=G)
project.param("foot_w", 96.0, "足の幅", group=G)
G = "骨盤"
project.param("pel_gap", 6.0, "左右の股ピッチモーターの背中どうしのすき間", group=G)
project.param("pel_t", 8.0, "骨盤の側板（モーターの前面を止める板）の厚み", group=G)
project.param("rot_gap", 1.5, "骨盤の側板と、回る腕のすき間", group=G)
G = "太もも・すね"
project.param("tube_a", 55.2, "太ももの八角筒の外側（中心から面まで）", group=G)
project.param("tube_i", 51.5, "太ももの八角筒の内側（RS03 の耳と出っ張りが通る）", group=G)
project.param("th_split", 286.0, "太ももの上下の継ぎ目（股の中心から）", group=G)
project.param("sp_len", 36.0, "太ももの差し込みの長さ", group=G)
project.param("ankm_z", 152.0, "足首ピッチモーター（RS03）の位置（ひざの軸から下へ）", group=G)
project.param("crank", 45.0, "足首のクランクとレバーの長さ（平行リンク、1:1）", group=G)
project.param("rod_y", 51.0, "足首ロッドの左右位置（脚の中心から外側へ）", group=G)
project.param("rod_len", 188.0, "足首ロッドの長さ（目の中心どうし。L_shank − ankm_z）", group=G)
project.param("sh_split", 296.0, "すねの上下の継ぎ目（ひざの軸から）", group=G)
G = "ヨー軸（股・腰）"
project.param("ring_t", 13.3, "軸受 6812 を抱えるリングの厚み（RS03 の前面から）", group=G)
project.param("yaw_gap", 1.0, "リングと上のリンクのすき間", group=G)

STRUCT = dict(material="PAHT-CF", density=1.06, shell=2.0, infill=0.40)
SOLID = dict(STRUCT, infill=1.0)                                    # 力が集まる部品は中まで詰める（充填率 100%）
ORANGE, BLUE, GREEN, GRAY, TEAL = "#e8833a", "#3f8fc4", "#58a55c", "#c9ced4", "#4aa3a2"


# ------------------------------------------------------------ 位置の計算
ROD_GAP = 9.2                                                      # ロッドの中心から、クランク・レバーの面まで


def pel_front(p):
    """骨盤の中心から、股ピッチモーターの前面まで"""
    m = MOT["RS04"]
    return p.pel_gap / 2 + m.L + m.Lb


def z_yaw_ear(p):
    """太もも座標での、ヨーモーター（RS03）の前面の高さ"""
    return -(K04.Rout + p.yaw_gap + p.ring_t)


def ank_ysf(p):
    """足首ピッチモーターの前面の y（クランク 13mm、ロッドエンドの半幅 6、M8 座金 2 枚 3.2 をとる）"""
    return p.rod_y - ROD_GAP - 13.0 - MOT["RS03"].fz


# モーター座標 → リンク座標
def M_hip_pitch(p):     # 骨盤座標（左）
    return frame((0, pel_front(p), 0), (-1, 0, 0), (0, 0, 1), (0, 1, 0))


def M_hip_roll(p):      # L1
    return frame((K04.x0, 0, 0), (0, 0, 1), (0, -1, 0), (1, 0, 0))


def M_hip_yaw(p):       # L3（出力は上向き = 股ロールの U の底板へ。固定側が太もも）
    return frame((0, 0, z_yaw_ear(p)), (-1, 0, 0), (0, -1, 0), (0, 0, 1))


def M_knee(p):          # L3
    return frame((0, K04.x0, -p.L_thigh), (0, 0, 1), (1, 0, 0), (0, 1, 0))


def M_ankle(p):         # L4。コネクタは上下（上 = ひざから来る線、下 = 足首へ行く線）。受け板の前後の帯を切らずに済む
    return frame((0, ank_ysf(p), -p.ankm_z), (1, 0, 0), (0, 0, -1), (0, 1, 0))


def M_aroll(p):         # L5
    return frame((K02.x0, 0, -p.ank_d), (0, 1, 0), (0, 0, 1), (1, 0, 0))


RHO_HIP = -90.0                                                     # 股ピッチのフランジの向き（ピンを後ろ・中央に置き、ボルトと受け板のねじが重ならないようにする）
Y_KNEE = frame((0, 0, 0), (0, 1, 0), (-1, 0, 0), (0, 0, 1))       # U 座標 → すね座標


# ------------------------------------------------------------ 骨盤（左右同じ部品を向かい合わせにする）
PEL_X, PEL_T, PEL_Z = 66.0, 5.5, 69.0                              # 外の半幅 x、前後の壁の厚み、上面の高さ
PEL_TIE = [(54.0, 51.0), (-54.0, 51.0), (50.0, -44.0), (-50.0, -44.0)]   # 左右を締める通しボルト M6×120 の位置 (x, z)
PEL_REC = 7.5                                                       # 同 頭とナットを沈める深さ（回る股ブラケット・太ももに当たらないように）
WAIST_BOLTS = [(sx * x, sy * y) for sx in (-1, 1) for sy in (-1, 1) for x, y in ((57.0, 33.0), (40.0, 52.0))]   # 腰の筒を止める M5（x, y）


@project.part(color=GRAY, qty=2, print_rotation=(-90, 0, 0), desc="骨盤（股ピッチモーターの前面を止める箱。左右同じ部品を 2 個）", **STRUCT)
def pelvis_half(p):
    yo = pel_front(p) + p.pel_t
    X, t, Z = PEL_X, PEL_T, PEL_Z
    out = [(-X, -38), (-X + 18, -59), (-20, -59), (20, -59), (X - 18, -59), (X, -38), (X, Z - 8), (X - 8, Z), (-X + 8, Z), (-X, Z - 8)]
    inn = [(-X + t, -70), (X - t, -70), (X - t, Z - 12), (X - t - 5, Z - 8), (-X + t + 5, Z - 8), (-X + t, Z - 12)]
    A = [prism(out, "y", 0, yo)]
    cuts = [prism(inn, "y", -1, pel_front(p))]
    cols = []
    for x, z in PEL_TIE:                                           # 通しボルトの柱
        sx = 1 if x > 0 else -1
        zt = z + (12.0 if z > 0 else 7.5)                           # 上の柱は天井とつなぐ
        w = [(x - sx * 7.5, z - 7.5), (x + sx * 12, z - 7.5), (x + sx * 12, zt), (x - sx * 7.5, zt)]
        cols.append(prism(w, "y", 0, yo) & prism(out, "y", 0, yo))
        cuts += [cyl(3.3, "y", -1, yo + 1, (x, z)), cyl(6.4, "y", yo - PEL_REC, yo + 1, (x, z))]
    # 腰の筒を止めるナットの受け（上の壁を下へ厚く）
    body = build(A, cuts[:1])
    s = fuse(body, *cols)
    c2 = cuts[1:]
    c2.append(cyl(60.4, "y", -1, pel_front(p)))                     # モーターの胴
    MP = M_hip_pitch(p)
    m = MOT["RS04"]
    c2.append(bore(32.2, "y", pel_front(p) - 1, yo + 1, (0, 0), None))
    for a in m.f_a:                                                # モーター前面の M4×10 ×10（ボタンボルト、頭は沈める）
        c = pol(m.f_r, a)
        c2 += [mv(cyl(2.25, "z", -1, 20, c), MP), mv(cyl(4.1, "z", 5.5, 20, c), MP)]
    for sx in (-1, 1):                                             # コネクタとケーブルの窓（前後）
        c2.append(box(*sorted((sx * 40, sx * 80)), -1, 20, -20, 20))
    for x, y in WAIST_BOLTS:
        if y > 0:
            c2 += [cyl(2.75, "z", Z - 20, Z + 1, (x, y)), nut(8.3, "z", Z - 30, Z - 5.5, (x, y), "-y")]
    return s.cut(*c2).clean()


@project.part(color=GRAY, qty=1, print_rotation=(180, 0, 0), desc="腰のハウジング（腰ヨーモーターと軸受 6812。骨盤の上に M5 ×8）", **STRUCT)
def waist_can(p):
    ze = z_waist_ear(p)
    z0 = PEL_Z
    A, cuts = yaw_housing(p, ze, z0, 2.0)
    X, Y = PEL_X - 1.0, 60.0
    A.append(prism(rect_c(X, Y, 14.0), "z", z0, z0 + 7.0))
    A.append(frustum(rect_c(X, Y, 14.0), z0 + 6.99, octagon(p.tube_a - 0.3, -22.5), z0 + 33.0))
    for a in (90, 270):                                            # コネクタの切り欠き（左右。下へ開く）
        cuts.append(window(a, 30, z0 - 1, z0 + 21, r0=36, r1=80, up=1))
    for x, y in WAIST_BOLTS:
        cuts += [cyl(2.75, "z", z0 - 1, z0 + 40, (x, y)), cyl(5.2, "z", z0 + 7.0, z0 + 45, (x, y))]
        ox, oy = (math.copysign(30, x), 0) if abs(x) > abs(y) else (0, math.copysign(30, y))     # ねじ頭の空間は外へ開く
        cuts.append(box(min(x, x + ox) - (5.2 if oy else 0), max(x, x + ox) + (5.2 if oy else 0),
                        min(y, y + oy) - (5.2 if ox else 0), max(y, y + oy) + (5.2 if ox else 0), z0 + 7.0, z0 + 45))
    return build(A, cuts)


def z_waist_ear(p):
    """骨盤座標での、腰ヨーモーター（RS03）の前面の高さ"""
    m = MOT["RS03"]
    return PEL_Z + 3.0 + m.L + m.Lb


def M_waist(p):
    return frame((0, 0, z_waist_ear(p)), (1, 0, 0), (0, 1, 0), (0, 0, 1))


# ------------------------------------------------------------ 股ロールの受け（股ピッチの出力 → ロールモーター）
@project.part(color=ORANGE, desc="股ブラケット（股ピッチのフランジ → ロールモーターの受け板）。中まで詰めて印刷", print_rotation=(0, -90, 0), **SOLID)
def hip_bracket(p):
    k, X = K04, K04.x0
    yi = pel_front(p) + p.pel_t + p.rot_gap - p.hip_y              # 内側の面
    yf = pel_front(p) + 0.5 - p.hip_y                              # フランジの面
    x0, x1 = X + k.z_plate, X - k.m.L                              # 受け板の後ろ・前
    xf = 38.0                                                      # 抱え込みの前の端
    A = [cyl(k.Rd, "x", x0, x1),
         prism([(yi, -50), (yi, 44), (yi + 15, 59), (-26, 59), (0, 30), (0, -30), (-44.0, -50)], "x", x0, xf)]
    boss = cyl(23.5, "y", yf, yi + 1)
    fill = box(x0, -8, yf, yi + 1, -16.6, 16.6) & cyl(30.2, "y", yf - 1, yi + 2)     # 印刷のとき下になる側を床まで埋める
    neck = (Pos(0, yi - 3.4, 0) * Rot(-90, 0, 0) * Cone(24.0, 31.0, 7.0)) & box(x0, 60, yi - 10, yi + 1, -40, 40)      # フランジの付け根を 45° で太らせる（骨盤の Φ64 の穴の中に収まる）
    A += [boss, fill, neck]
    MR = M_hip_roll(p)
    cuts = [mv(c, MR) for c in plate_cuts(k, None, notches=(0.0,), notch_w=19.0, skip=(18, 342))]
    cuts.append(cyl(60.35, "x", x1, xf + 5))                       # ロールモーターの胴
    # 股ピッチのフランジ: M5×20 ×9。ねじは外側の壁の穴を通した長い六角レンチで締める
    MP = frame((0, pel_front(p) - p.hip_y, 0), (-1, 0, 0), (0, 0, 1), (0, 1, 0))
    m = MOT["RS04"]
    cuts += [mv(c, MP) for c in flange_cuts("RS04", 0.5, 18.0, "-x", under=14.0, rho=RHO_HIP, through=4.0)]
    for a in m.fl_a:
        x, z = pol(m.fl_r, a + RHO_HIP)
        if -x < 6:                                                 # 外側の壁にあける、六角レンチの通り道（Φ6）
            cuts.append(cyl(3.0, "y", 30, 70, (-x, z)))
    yh = yf + 14.0                                                 # ねじ頭の座。受け板の側の 6 本は、まとめて掘って工具の空間にする
    for s in (-1, 1):
        cuts.append(prism([(-20.4, yh), (5.5, yh), (13.5, yh + 8.0), (13.5, -28), (-20.4, -28)], "z", *sorted((s * 5.8, s * 22.8))))
        cuts.append(prism([(-20.4, yh), (5.5, yh), (13.0, yh + 7.5), (-20.4, yh + 7.5)], "z", *sorted((s * 4.2, s * 6.0))))
    return build(A, cuts)


# ------------------------------------------------------------ 共通の U（股ロール・ひざ、左右で 4 個とも同じ）
Y_PITCH = (-21.0, 8.5, 38.0)                                       # すねを止める M5 の位置（U の X）


@project.part(name="yoke_leg", color=BLUE, qty=4, print_rotation=(90, 0, 0), desc="脚の U（股ロール・ひざで共通、左右共通）", **STRUCT)
def yoke_leg(p):
    k = K04
    zi, zo = -k.Rin, -k.Rout
    m3 = MOT["RS03"]
    cuts = []
    for a in m3.fl_a:                                              # ヨーモーターのフランジへ（カラーを挟んで M4×25）
        c = pol(m3.fl_r, a + 90)
        cuts += [cyl(2.25, "z", zo - 1, zi + 1, c), bore(4.0, "z", zi - 4.3, zi + 1, c, "+y")]
    for a in PINS:
        cuts.append(cyl(2.0 + p.fit_pin, "z", zo - 1, zi - 2.0, pol(m3.pin_r, a + 90)))
    for x in Y_PITCH:                                              # すねの天板へ（M5×22）
        for sy in (-1, 1):
            cuts += [cyl(2.75, "z", zo - 1, zi + 1, (x, sy * 36)), bore(4.9, "z", zi - 5.2, zi + 1, (x, sy * 36), "+y")]
    return yoke(k, cuts, under=10.0, ztop=33.0)


@project.part(name="pivot_leg", color=ORANGE, qty=4, print_rotation=(0, -90, 0), desc="脚の軸受ピン（中空 Φ21、モーターのケーブルを通す）", **STRUCT)
def pivot_leg(p):
    return pivot(K04)


@project.part(color=ORANGE, qty=3, print_rotation=(180, 0, 0), desc="ヨー軸のカラー（フランジと上のリンクの間、軸受 6812 の内輪が入る。股 2・腰 1）", **STRUCT)
def yaw_collar(p):
    """局所: z=0 がフランジの面、上へ。"""
    m = MOT["RS03"]
    h = p.ring_t + p.yaw_gap - m.fz
    s = cyl(30.0 - p.fit_i, "z", 0.9, h) + cyl(23.2, "z", 0, 1.0)
    cuts = [cyl(2.25, "z", -1, h + 1, pol(m.fl_r, a + 90)) for a in m.fl_a] + [cyl(2.0 + p.fit_pin, "z", -1, h + 1, pol(m.pin_r, a + 90)) for a in PINS]
    return s.cut(cyl(9.0, "z", -1, h + 1), *cuts).clean()


# ------------------------------------------------------------ 太もも
def yaw_housing(p, z_ear, z_end, z_chamfer=5.0):
    """ヨー軸のハウジング: 軸受リング＋八角筒（z 下向きに伸びる）。戻り値 (adds, cuts)。up = −z で印刷"""
    m = MOT["RS03"]
    zt = z_ear + p.ring_t
    ao, ai = p.tube_a, p.tube_i
    A = [prism(octagon(ao), "z", z_end, zt - z_chamfer)]
    top = prism(octagon(ao), "z", zt - z_chamfer, zt)
    A.append(top)
    d, D, w, _ = BRG["6812"]
    cuts = [prism(octagon(ai), "z", z_end - 1, z_ear), cyl(D / 2 + p.fit_o, "z", zt - w - 0.2, zt + 1), cyl(36.65, "z", z_ear - 1, zt + 1)]
    for a in m.f_a:
        c = pol(m.f_r, a)
        cuts += [cyl(2.25, "z", z_ear - 1, zt + 1, c), cyl(4.0, "z", z_ear + 7.0, zt + 1, c)]
    # 上の角を落とす（脚を内へ寄せたときに骨盤に当たらないように）
    c = z_chamfer
    rim = prism(octagon(ao + 8), "z", zt - c, zt + 1)
    cone = Pos(0, 0, zt - c) * extrude(Polygon(*octagon(ao), align=None), c + 1, taper=45)
    cuts.append(rim - cone)
    return A, cuts


def knee_relief(p):
    """ひざを 120° まで曲げたとき、ふくらはぎの後ろの面が当たる所（太ももの後ろ下の角）を斜めに落とす形"""
    zk = -p.L_thigh
    d = 57.5 + 1.5
    f = lambda x: zk + (d - 0.5 * x) / 0.8660
    return prism([(-27.2, zk), (-27.2, f(-27.2)), (-80, f(-80)), (-80, zk)], "y", -80, 80)


def window(axis_deg, w, z0, z1, r0=30.0, r1=70.0, up=-1):
    """筒の壁の窓。上（印刷の上側）を 45° の山形にする"""
    s = up
    h = w / 2 - 6
    if s < 0:
        pts = [(-w / 2, z1), (w / 2, z1), (w / 2, z0 + h), (6, z0), (-6, z0), (-w / 2, z0 + h)]
    else:
        pts = [(-w / 2, z0), (w / 2, z0), (w / 2, z1 - h), (6, z1), (-6, z1), (-w / 2, z1 - h)]
    return mv(prism(pts, "x", r0, r1), Rz(axis_deg))


@project.part(color=BLUE, qty=2, print_rotation=(180, 0, 0), desc="太もも上（ヨーモーターと軸受 6812 を収める八角筒。左右共通）", **STRUCT)
def thigh_upper(p):
    ze, zb = z_yaw_ear(p), -p.th_split
    A, cuts = yaw_housing(p, ze, zb)
    # 下の端の内側を 45° に落とす（下側の部品の肩とかみ合う）
    cuts.append(Pos(0, 0, zb - 0.01) * extrude(Polygon(*octagon(p.tube_i + 3.0), align=None), 3.0, taper=45))
    for a in (90, 270):                                            # コネクタの窓（左右）
        cuts.append(window(a, 34, ze - 92, ze - 34))
    for a in (0, 180):                                             # 軽量化と配線の窓（前後）
        cuts.append(window(a, 30, ze - 128, ze - 58))
    for a in (90, 270):
        cuts.append(window(a, 30, ze - 152, ze - 104))
    zs = zb + p.sp_len / 2
    for i in range(8):
        cuts.append(mv(cyl(2.75, "x", 40, 70, (0, zs)), Rz(45 * i)))
    cuts.append(knee_relief(p))
    return build(A, cuts)


@project.part(color=BLUE, qty=1, print_rotation=(180, 0, 0), desc="太もも下（上の筒への差し込み＋ひざモーターの受け板）", **STRUCT)
def thigh_lower(p):
    k = K04
    zk, zs = -p.L_thigh, -p.th_split
    a = p.tube_i - 0.25
    y0, y1 = k.x0 + k.z_plate, k.x0 - k.m.L                         # 受け板（内側）の y
    yl = k.x0 - 0.6                                                # 抱え込みの外側の端
    A = [prism(octagon(a), "z", zs - 0.5, zs + p.sp_len),
         Pos(0, 0, zs - 3.0) * extrude(Polygon(*octagon(p.tube_a), align=None), 3.2, taper=45),      # 肩（筒の下端の 45° と合う）
         prism(octagon(p.tube_a), "z", zs - 3.0 - 1.5, zs - 2.9)]
    # 首（U の腕の間に収まる幅）と抱え込み
    neck = [(-27, zs - 3.5), (47, zs - 3.5), (52, zs - 26), (56, zk + 34), (46, zk + 34), (-24, zk + 40), (-27, zk + 60.6)]
    A.append(prism(neck, "y", y0, yl) - prism([(47, 30.5), (70, 7.5), (70, 60), (17.5, 60)], "z", zk, zs + 2))      # 前・外側の角は筒の面に合わせて落とす
    q = k.Rd / math.sqrt(2)
    A.append(prism([(-27, zk + 2 * q - 27), (-q, zk + q), (0, zk), (0, zk + 50)], "y", y0, y1))      # 受け板の後ろ上（印刷で下になる側を 45° に）
    A.append(cyl(k.Rd, "y", y0, y1, (0, zk)))                      # 受け板
    MK = M_knee(p)
    cuts = [mv(c, MK) for c in plate_cuts(k, "-x", notches=(), skip=(18, 342))]
    cuts.append(cyl(60.35, "y", y1, yl + 5, (0, zk)))
    # 差し込みの中の空洞（45° で閉じる）と、コネクタへ下りるケーブルの通り道
    ai = a - 6.5
    zt = zs + p.sp_len
    cuts.append(prism(octagon(ai), "z", zt - 8, zt + 1))
    cuts.append(Pos(0, 0, zt - 8 + 0.01) * Rot(180, 0, 0) * extrude(Polygon(*octagon(ai), align=None), 40.0, taper=45))
    yc = k.x0 + sum(k.m.conn_z) / 2                                # コネクタの中心の y
    cuts.append(box(-19, 19, yc - 4.9, yc + 8.0, zk + k.m.conn_r - 8, zt - 34))
    # 差し込みを止める M5×16 と六角ナット（中の空洞側から入れる）
    zm = zs + p.sp_len / 2
    for i in range(8):
        cuts.append(mv(cyl(2.75, "x", 24, 70, (0, zm)), Rz(45 * i)))
        cuts.append(mv(nut(8.3, "x", 18, a - 7.5, (0, zm), "-z"), Rz(45 * i)))
    cuts.append(knee_relief(p) - cyl(67.0, "y", -90, 90, (0, zk)))
    return build(A, cuts)


# ------------------------------------------------------------ すね
SH_X, SH_Y, SH_T, SH_C = 32.0, 27.0, 4.5, 8.0                        # すねの筒（外の半幅 x, y、肉厚、面取り）


@project.part(color=GREEN, qty=1, print_rotation=(180, 0, 0), desc="すね上（ひざの U の下に付く。足首ピッチモーターの受け板＋筒）", **STRUCT)
def shank_upper(p):
    m = MOT["RS03"]
    zt, zm, zb = -K04.Rout, -p.ankm_z, -p.sh_split
    ysf = ank_ysf(p)
    yr = ysf - m.L                                                 # モーターの後ろ面
    y0 = -SH_Y
    X = 57.5
    zk = zm - 50.0                                                 # 壁がすぼみ始める高さ
    out = [(-X, zt), (X, zt), (X, zk), (SH_X, zk - (X - SH_X)), (SH_X, zb), (-SH_X, zb), (-SH_X, zk - (X - SH_X)), (-X, zk)]
    xi = 50.6
    A = [prism(out, "y", y0, yr),                                   # 内側の板（モーターの受け）
         box(-46, 46, y0, 47.0, zt - 10.0, zt)]                     # 天板
    for s in (-1, 1):                                              # 前後の壁
        t = SH_T
        w = [(s * X, zt), (s * X, zk), (s * SH_X, zk - (X - SH_X)), (s * SH_X, zb), (s * (SH_X - t), zb),
             (s * (SH_X - t), zk - (X - SH_X) + 2), (s * xi, zk + (xi - X) + 9.0), (s * xi, zt)]
        A.append(prism(w, "y", y0, SH_Y))
        # 天板の張り出しを支える三角
        g = [(y0, zt), (47.0, zt), (47.0, zt - 10), (SH_Y + 0.5, zt - 17), (SH_Y + 0.5, zt - 30), (y0, zt - 30)]
        A.append(prism(g, "x", *sorted((s * 41.0, s * 46.0))))
    ap = zk - (X - SH_X) - 4
    b_ = SH_X - SH_T - 18.0                                        # 45° で寄せてから、幅 36mm の橋渡しで閉じる
    lat = [(-SH_X, zb), (SH_X, zb), (SH_X, ap + 2), (SH_X - SH_T, ap), (18.0, ap - b_), (-18.0, ap - b_), (-SH_X + SH_T, ap), (-SH_X, ap + 2)]
    A.append(prism(lat, "y", SH_Y - SH_T, SH_Y))                   # 外側の壁
    # モーターのすぐ下を、内側の板から外側の壁へ 45° の斜めの板でふさぐ（開いた断面のままだと、ねじりと横曲げに弱い）
    zw, tw = zm - 56.0, 7.0
    A.append(prism([(yr - 1, zw + 1), (SH_Y, zw - (SH_Y - yr)), (SH_Y, zw - (SH_Y - yr) - tw), (yr - 1, zw + 1 - tw)], "x", -X + 3, X - 3) & prism(out, "y", -40, 40))
    cuts = []
    # 筒の中（天井は斜めの板に沿わせる）
    zi = zk - 34.0
    y1 = yr - (zi - (zw - tw))
    cav = prism([(-30, zb - 2), (30, zb - 2), (30, zi - (30 - y1)), (y1, zi), (-30, zi)], "x", -40, 40)
    cuts.append(prism(rect_c(SH_X - SH_T, SH_Y - SH_T, SH_C - 2.6), "z", zb - 1, zi + 1) & cav)
    # 筒の角の面取り（上の端は 0 から少しずつ深くする）
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = SH_C
            tri = [(sx * (SH_X + 1), sy * (SH_Y - c - 1)), (sx * (SH_X + 1), sy * (SH_Y + 1)), (sx * (SH_X - c - 1), sy * (SH_Y + 1))]
            tip = [(sx * (SH_X + 1), sy * (SH_Y + 0.7)), (sx * (SH_X + 1), sy * (SH_Y + 1)), (sx * (SH_X + 0.7), sy * (SH_Y + 1))]
            cuts.append(prism(tri, "z", zb - 1, zk - 36))
            cuts.append(frustum(tri, zk - 36.01, tip, zk - 20))
    cuts.append(box(-6.5, 6.5, y0 - 1, -SH_Y + SH_T + 1, zi - 10, zm - 74))      # 下のコネクタの線を筒の中へ
    MA = M_ankle(p)
    # ケースの穴と取付ねじ（M4×20 ×4、内側から）
    cuts += [mv(c, MA) for c in rear_holes("RS03", y0 - ysf, "+y") + head_relief("RS03", "+y")]
    cuts.append(mv(bore(m.Rb + 0.8, "z", y0 - ysf - 1, -m.L + 1, (0, 0), "+y"), MA))
    yc0, yc1 = y0 - 1, ysf + m.conn_z[1] + 1.5                     # コネクタの切り欠き（上下）
    cuts.append(box(-13.2, 13.2, yc0, yc1, zm + 33, zt - 8.0))         # 上: 天板の下まで（ひざから来る線）
    cuts.append(prism([(-13.2, zm - 33), (13.2, zm - 33), (13.2, zm - 69), (6.5, zm - 75.7), (-6.5, zm - 75.7), (-13.2, zm - 69)], "y", yc0, yc1))      # 下: 45° の山形
    cuts.append(box(48, 52.6, yr, 60, zm - 9.7, zm + 9.7))           # RS03 の胴の出っ張りの逃げ（前の壁）
    # ひざの U へ（M5×22 ×6、ナットは天板の下）
    for y in Y_PITCH:
        for s in (-1, 1):
            cuts.append(cyl(2.75, "z", zt - 12, zt + 1, (s * 36, y)))
            cuts.append(hexa(8.3, "z", zt - 31, zt - 9.0, (s * 36, y), rot=30))
    cuts.append(Pos(0, 0, zb - 0.01) * extrude(Polygon(*rect_c(SH_X - SH_T + 3.2, SH_Y - SH_T + 3.2, SH_C - 2.6 + 1.9), align=None), 3.2, taper=45))
    # 継ぎ目の通しボルト M5（左右方向 2、前後方向 2）
    for x in (-13, 13):
        cuts.append(cyl(2.75, "y", -40, 40, (x, zb + 10)))
    for y in (-10, 10):
        cuts.append(cyl(2.75, "x", -40, 40, (y, zb + 22)))
    return build(A, cuts)


@project.part(color=GREEN, qty=2, print_rotation=(180, 0, 0), desc="すね下（足首ピッチ軸のフォーク。左右共通）", **STRUCT)
def shank_lower(p):
    zb, za = -p.sh_split, -p.L_shank
    g = 0.2
    sx, sy = SH_X - SH_T - g, SH_Y - SH_T - g
    A = [prism(rect_c(sx, sy, SH_C - 2.6), "z", zb - 1, zb + 32),
         prism(rect_c(SH_X, SH_Y, SH_C), "z", za + 21, zb - 1.6),
         Pos(0, 0, zb - 1.7) * extrude(Polygon(*rect_c(SH_X - 1.4, SH_Y - 1.4, SH_C - 0.6), align=None), 4.8, taper=45)]
    for s in (-1, 1):
        A.append(box(-17, 17, *sorted((s * 19.2, s * 29.2)), za, zb - 6))
        A.append(cyl(17, "y", s * 19.2, s * 29.2, (0, za)))
    d, D, w, _ = BRG["6001"]
    cuts = [box(-60, 60, -19.2, 19.2, za - 30, za + 21)]
    for s in (-1, 1):
        cuts.append(bore(D / 2 + p.fit_o, "y", s * 29.2 - s * (w + 0.2), s * 31, (0, za), "-z"))
        cuts.append(bore(D / 2 - 2.2, "y", s * 18, s * 31, (0, za), "-z"))
    # 差し込みの中の空洞
    cuts.append(prism([(-18, zb + 33), (18, zb + 33), (18, zb + 4), (5, zb - 9), (-5, zb - 9), (-18, zb + 4)], "y", -13, 13) & box(-40, 40, -5.5, 5.5, zb - 20, zb + 40))
    for x in (-13, 13):
        cuts.append(cyl(2.75, "y", -40, 40, (x, zb + 10)))
    for y in (-10, 10):
        cuts.append(cyl(2.75, "x", -40, 40, (y, zb + 22)))
    return build(A, cuts)


@project.part(color=ORANGE, qty=2, print_rotation=(-90, 0, 0), desc="足首クランク（RS03 の出力 → ロッド。左右共通）", **STRUCT)
def ankle_crank(p):
    """局所: 原点 = モーター軸とフランジの面、y = 出力側、腕は +x"""
    t0, t1 = 1.0, 13.0
    r = p.crank
    A = [cyl(23.2, "y", 0, t0 + 0.5), cyl(25.5, "y", t0, t1), cyl(12.5, "y", t0, t1, (r, 0)),
         prism([(0, -25.5), (12, -22.4), (r, -12.5), (r, 12.5), (12, 22.4), (0, 25.5)], "y", t0, t1)]
    M = frame((0, -MOT["RS03"].fz, 0), (1, 0, 0), (0, 0, -1), (0, 1, 0))
    cuts = [mv(c, M) for c in flange_cuts("RS03", MOT["RS03"].fz, MOT["RS03"].fz + t1, None, under=8.2, rho=90.0 - 90.0, center=True)]
    cuts.append(cyl(4.05, "y", -2, t1 + 1, (r, 0)))
    cuts.append(hexa(13.2, "y", -2, 7.0, (r, 0)))                   # M8 ボルトの頭（六角）の座
    return build(A, cuts)


# ------------------------------------------------------------ 足首と足
@project.part(color=TEAL, qty=1, print_rotation=(0, -90, 0), desc="足首ブロック（ピッチ軸・ロッドのレバー・ロールモーターの受け板）。中まで詰めて印刷", **SOLID)
def ankle_block(p):
    k, X, zr = K02, K02.x0, -p.ank_d
    x0, x1 = X + k.z_plate, X - k.m.L
    L, yr = p.crank, p.rod_y - ROD_GAP
    A = [cyl(k.Rd, "x", x0, x1, (0, zr)),
         prism([(x0, zr + 10), (x0, 2.5), (-13.8, 14), (-8, 16.5), (8, 16.5), (14.5, 10), (19, 2), (19, zr + 30), (x1 + 0.1, zr + 30), (x1 + 0.1, zr + 10)], "y", -18.2, 18.2),
         cyl(16.5, "y", -18.2, 18.2) & box(-20, 20, -30, 30, -16, 20),
         # ロッドのレバーへの渡り。すねのフォークの先（半径 17、後ろへ 40° まで倒れる）の下と後ろを、できるだけ太く埋める
         prism([(x0, -60), (x0, 0.0), (-13.6, -11.8), (-8.0, -16.0), (-2.1, -18.0), (-2.1, -60)], "y", 17.0, yr),
         prism([(x0, -42), (x0, 0.0), (-13.6, -11.8), (-8.0, -16.0), (-2.1, -18.0), (-2.1, -42)], "y", -30.4, -17.0),
         prism([(x0, -60), (x0, 7), (-11, 21), (11, 21), (30, 14), (L, 13), (L, -13), (12, -40), (-2.1, -60)], "y", 30.4, yr),
         cyl(13, "y", 30.4, yr, (L, 0))]
    MA = M_aroll(p)
    cuts = [mv(c, MA) for c in plate_cuts(k, None, notches=(180.0,), notch_w=11.0)]      # 配線は内側のコネクタだけ使う
    cuts.append(cyl(k.m.R + 0.35, "x", x1, 40, (0, zr)))
    cuts.append(bore(6.05, "y", -40, 30.5, (0, 0), "+x"))
    for s in (-1, 1):                                              # すねのフォークの先が回る空間
        cuts.append(cyl(17.9, "y", s * 18.2, s * 30.4))
    cuts.append(bore(10.5, "y", 30.3, 60, (0, 0), "+x"))             # ショルダーボルトの頭の逃げ
    cuts.append(bore(4.05, "y", 29, 60, (L, 0), "+x"))
    cuts.append(nut(13.2, "y", 30, 35.6, (L, 0), "+x"))
    return build(A, cuts)


@project.part(color=TEAL, qty=2, print_rotation=(0, 0, 0), desc="足（ロールモーターを前後の柱で両持ち。左右共通）", **STRUCT)
def foot(p):
    k, X = K02, K02.x0
    zt, zb = -p.ank_h + p.sole_t + 8.0, -p.ank_h + p.sole_t
    W, xf, xb = p.foot_w / 2, p.foot_front, -p.foot_back
    base = [(xb, -W + 22), (xb, W - 22), (xb + 16, W - 4), (xb + 34, W), (xf - 62, W), (xf - 22, W - 12), (xf, W - 34), (xf, -W + 34), (xf - 22, -W + 12), (xf - 62, -W), (xb + 34, -W), (xb + 16, -W + 4)]
    fa, fb = X + k.zfi, X + k.z_front
    ra, rb = X + k.z_back, X + k.z_arm
    A = [prism(base, "z", zb, zt)]
    up = [(-36, zt - 1), (36, zt - 1), (36, zt + 14), (19, 6), (11, 19), (-11, 19), (-19, 6), (-36, zt + 14)]
    A.append(prism(up, "x", fa, fb))
    upr = [(-36, zt - 1), (36, zt - 1), (36, zt + 14), (24, 6), (11, 23), (-11, 23), (-24, 6), (-36, zt + 14)]
    A.append(prism(upr, "x", ra, rb))
    for s in (-1, 1):
        # 縁のリブ（前の柱からつま先へ低くなる）
        y0, y1 = sorted((s * 30.5, s * 36.5))
        A.append(prism([(ra, zt - 1), (ra, zt + 14), (fb, zt + 22), (fb + 8, zt + 22), (xf - 32, zt + 3), (xf - 32, zt - 1)], "y", y0, y1))
        A.append(prism([(ra + 1, zt - 1), (ra + 1, zt + 14), (ra - 4, zt + 14), (xb + 14, zt + 2), (xb + 14, zt - 1)], "y", *sorted((s * 26.5, s * 32.5))))
    M = frame((X, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
    cuts = [mv(c, M) for c in flange_cuts("RS02", k.zfi, k.z_front, "+y", None, pin_dep=k.tf + 1.0)]
    d, D, w, _ = BRG[k.brg]
    rs = d / 2 + 3.0
    cuts.append(bore(rs + 0.1, "x", ra - 1, rb + 1, (0, 0), "+z"))
    for a in (90, 210, 330):
        c = pol(rs + CAP_B[3], a)
        cuts += [cyl(1.7, "x", ra - 1, rb + 1, c), nut(5.8, "x", rb - 2.6, rb + 1, c, "+z")]
    cuts.append(cyl(k.m.R + 2.6, "x", rb, fa, (0, 0)))              # モーターの下の逃げ
    for x in (62, 92, 118):
        cuts.append(box(x - 8, x + 8, -20 if x < 110 else -12, 20 if x < 110 else 12, zb - 1, zt + 1))
    return build(A, cuts)


@project.part(kind="purchased", mass_g=125.0, color="#2a2a2a", qty=2, desc="靴底（天然ゴムシート 5mm を足の形に切って接着）")
def sole(p):
    zb = -p.ank_h
    W, xf, xb = p.foot_w / 2, p.foot_front, -p.foot_back
    base = [(xb, -W + 22), (xb, W - 22), (xb + 16, W - 4), (xb + 34, W), (xf - 62, W), (xf - 22, W - 12), (xf, W - 34), (xf, -W + 34), (xf - 22, -W + 12), (xf - 62, -W), (xb + 34, -W), (xb + 16, -W + 4)]
    return prism(base, "z", zb, zb + p.sole_t)


@project.part(name="pivot_small", color=ORANGE, qty=4, print_rotation=(0, -90, 0), desc="腕・足首の軸受ピン（中空）", **STRUCT)
def pivot_small(p):
    return pivot(K02)


@project.part(kind="purchased", mass_g=62.0, color="#b9bec5", qty=2, desc="足首ピッチ軸: ショルダーボルト Φ12×60（M10）＋ナット・スペーサ")
def ankle_bolt(p):
    s = fuse(cyl(5.99, "y", -29.3, 30.7), cyl(9.0, "y", 29.3, 37.3), cyl(5.0, "y", -42, -29), cyl(8.2, "y", -40, -30.2))
    return s


# ------------------------------------------------------------ 配置（左脚の座標で組み、右は左右反転）
LEG_J = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


def leg_frames(p, q):
    """左脚の各リンクの座標（骨盤座標で）。q = 関節角 [度]。符号は右ねじ（+y, +x, +z まわり）＝ URDF と同じ"""
    L0 = np.eye(4)
    Hc = T(0, p.hip_y, 0)
    L1 = Hc @ Ry(q[0])
    L2 = L1 @ Rx(q[1])
    L3 = L2 @ Rz(q[2])
    L4 = L3 @ T(0, 0, -p.L_thigh) @ Ry(q[3])
    L5 = L4 @ T(0, 0, -p.L_shank) @ Ry(q[4])
    L6 = L5 @ T(0, 0, -p.ank_d) @ Rx(q[5])
    return [L0, L1, L2, L3, L4, L5, L6]


def motor_insts(name, mot, M, link, child, Mchild_rel, rho=0.0, plugs=None):
    """モーター 1 個分: 固定側は link、出力フランジは child に付く。Mchild_rel = child 座標でのモーター座標（関節角 0 のとき）。
    plugs = 実際に使うコネクタの角度（M 座標）。その向きだけ、プラグとケーブルの空間を検査に入れる"""
    k = mot.lower()
    c = MOT[mot].conn
    out = [(f"{name}_m", k, M, link), (f"{name}_out", k + "_out", Mchild_rel @ Rz(rho), child)]
    for i, a in enumerate((c[0],) if plugs is None else plugs):
        out.append((f"{name}_plug{i}", k + "_plug", M @ Rz(a - c[0]), link))
    return out


def leg_parts(p):
    """[(名前, 部品, リンク内の配置, リンク番号 0..6)]。左脚"""
    I = np.eye(4)
    D = T(0, -p.hip_y, 0)
    P = []
    # 股ピッチ（固定側は骨盤）
    MP = M_hip_pitch(p)
    P += motor_insts("hip_pitch", "RS04", MP, 0, 1, D @ MP, RHO_HIP)
    P.append(("hip_bracket", "hip_bracket", I, 1))
    # 股ロール
    MR = M_hip_roll(p)
    P += motor_insts("hip_roll", "RS04", MR, 1, 2, T(K04.x0, 0, 0) @ TO_YM)
    P += [("hip_yoke", "yoke_leg", I, 2), ("hip_pivot", "pivot_leg", I, 2),
          ("hip_roll_brg", "brg6806", T(K04.x0 + K04.z_plate, 0, 0) @ TO_YM, 1)]
    # 股ヨー（固定側 = 太もも、出力 = 股ロールの U）
    MY = M_hip_yaw(p)
    ze = z_yaw_ear(p)
    P += motor_insts("hip_yaw", "RS03", MY, 3, 2, T(0, 0, ze), 90.0, (90.0, 270.0))
    P += [("hip_collar", "yaw_collar", T(0, 0, ze + MOT["RS03"].fz), 2), ("hip_yaw_brg", "brg6812", T(0, 0, ze + p.ring_t - 10.1), 3),
          ("thigh_upper", "thigh_upper", I, 3), ("thigh_lower", "thigh_lower", I, 3)]
    # ひざ
    MK = M_knee(p)
    K = T(0, 0, p.L_thigh)
    P += motor_insts("knee", "RS04", MK, 3, 4, Y_KNEE @ T(K04.x0, 0, 0) @ TO_YM)
    P += [("knee_yoke", "yoke_leg", Y_KNEE, 4), ("knee_pivot", "pivot_leg", Y_KNEE, 4),
          ("knee_brg", "brg6806", T(0, 0, -p.L_thigh) @ Y_KNEE @ T(K04.x0 + K04.z_plate, 0, 0) @ TO_YM, 3),
          ("shank_upper", "shank_upper", I, 4), ("shank_lower", "shank_lower", I, 4)]
    # 足首ピッチ（平行リンク）
    MA = M_ankle(p)
    P += motor_insts("ankle_pitch", "RS03", MA, 4, "crank", frame((0, -MOT["RS03"].fz, 0), (1, 0, 0), (0, 0, -1), (0, 1, 0)), 0.0, (90.0, 270.0))
    P += [("ankle_crank", "ankle_crank", I, "crank"), ("ankle_rod", "ankle_rod", I, "rod"),
          ("ankle_bolt", "ankle_bolt", I, 5), ("ankle_block", "ankle_block", I, 5),
          ("ankle_brg_o", "brg6001", T(0, 29.2 - 8.1, -p.L_shank) @ Rx(-90), 4), ("ankle_brg_i", "brg6001", T(0, -29.2 + 0.1, -p.L_shank) @ Rx(-90), 4)]
    # 足首ロール
    MO = M_aroll(p)
    P += motor_insts("ankle_roll", "RS02", MO, 5, 6, frame((K02.x0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)), 0.0, (180.0,))
    P += [("ankle_roll_brg", "brg6804", T(K02.x0 + K02.z_plate + 0.1, 0, -p.ank_d) @ TO_YM, 5), ("ankle_pivot", "pivot_small", I, 6),
          ("foot", "foot", I, 6), ("sole", "sole", I, 6)]
    return P


TO_YM = frame((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))
HANDED = {"hip_bracket", "thigh_lower", "shank_upper", "ankle_block"}       # 左右で形が違う（右は左右反転した部品 *_R）
MIR_X = np.diag([-1.0, 1.0, 1.0, 1.0])                                  # 出力フランジの穴の並びは局所 x → −x で対称
MIR_E = {"rs03_plug": MIR_X, "rs06_plug": MIR_X, "ankle_rod": MIR_X, "ankle_crank": np.diag([1.0, 1.0, -1.0, 1.0]), "ankle_bolt": np.diag([1.0, 1.0, -1.0, 1.0])}


def leg_insts(p, q, side, base=np.eye(4)):
    """side = 'L' / 'R'。q = その脚の関節角 [度]（URDF の符号）"""
    S = S_Y
    ql = q if side == "L" else (q[0], -q[1], -q[2], q[3], q[4], -q[5])
    F = leg_frames(p, ql)
    a = math.radians(ql[4])
    C0 = T(0, ank_ysf(p) + MOT["RS03"].fz, -p.ankm_z)
    Fx = {"crank": F[4] @ C0 @ Ry(ql[4]), "rod": F[4] @ T(p.crank * math.cos(a), p.rod_y, -p.ankm_z - p.crank * math.sin(a))}
    out = []
    for name, part, M, link in leg_parts(p):
        W = (Fx[link] if isinstance(link, str) else F[link]) @ M
        if side == "R":
            E = MIR_E.get(part, MIR_X if part.endswith("_out") else S)
            if name == "ankle_pitch_out":                          # クランク（上下を反転して使う）の穴の並びに合わせて回しておく
                E = S
            W = S @ W @ E
            if part in HANDED:
                part = part + "_R"
        lk = {"crank": "crank", "rod": "rod"}.get(link, link)
        out.append(Inst(f"{side}_{name}", part, base @ W, f"{side}{lk}"))
    return out


for _h in sorted(HANDED):
    project.mirrored(_h, _h + "_R")


def pelvis_insts(p):
    out = [Inst("pelvis_L", "pelvis_half", np.eye(4), "base"), Inst("pelvis_R", "pelvis_half", Rz(180), "base"),
           Inst("waist_can", "waist_can", np.eye(4), "base")]
    return out


# ------------------------------------------------------------ 試し刷り
@project.part(color="#c9b458", qty=0, desc="試し刷り: 軸受 6812（輪）・6804（板の穴）・6806（立った壁の穴）、ピン Φ4、タッピング M3・M2.5、ナット M5 のはめ合い", **STRUCT)
def fit_gauge(p):
    """大きな部品を刷る前に、軸受とピンのはめ合いを確かめる小片。きつい・ゆるいときは fit_o / fit_i / fit_pin を直す"""
    A = [cyl(43.6, "z", 0, 7.0), prism(rect_c2(38, 98, -24, 24, 4), "z", 0, 8.0), box(94.0, 102.5, -28, 28, 0, 36), cyl(28.0, "x", 94.0, 102.5, (0, 33.0))]
    c = (66.0, 0.0)
    cuts = [cyl(39.0 + p.fit_o, "z", -1, 8.1), cyl(16.0 + p.fit_o, "z", 1.2, 9, c), cyl(13.8, "z", -1, 9, c), bore(21.0 + p.fit_o, "x", 93, 101.3, (0, 33.0), "+z"), bore(18.8, "x", 93, 104, (0, 33.0), "+z")]
    cuts += [cyl(2.0 + p.fit_pin, "z", -1, 9, (87.0, y)) for y in (-18.0, 18.0)]
    cuts += [cyl(1.25, "z", -1, 9, (78.0, 18.5)), cyl(1.05, "z", -1, 9, (78.0, -18.5))]
    for y in (-18.0, 18.0):
        cuts += [cyl(2.75, "z", -1, 9, (49.0, y)), hexa(8.3, "z", 3.8, 9, (49.0, y))]
    return build(A, cuts)
