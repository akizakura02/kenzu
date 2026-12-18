"""胴体（腰ヨーの上）。座標は骨盤と同じ（原点 = 股の高さ、z 上）。腰ヨーは z 軸まわり。

  アルミフレーム 2020 ×4 本を背骨にして、下 = 腰のフランジへつながる床、上 = 首の台、横 = 肩モーターの台。
  背中側に電池 2 本（縦置き）、お腹側に電源基板と Jetson、その上の棚に DC-DC と CAN ハブ。
"""
from .base import *                     # noqa: F401,F403
from .base import math, np
from .hw import BRG, MOT, PINS, SV, ext2020
from .kit import BHEAD, CLR, HEAD, NUT, flange_cuts, nut
from .leg import GRAY, MIR_X, ORANGE, PEL_Z, STRUCT, M_waist, motor_insts, z_waist_ear

G = "胴体"
project.param("ext_x", 57.0, "アルミフレームの前後位置 ±", group=G)
project.param("ext_y", 78.0, "アルミフレームの左右位置 ±（電池 2 本が間に入る）", group=G)
project.param("ext_L", 360.0, "アルミフレーム 2020 の長さ（両端 M5 タップ）", group=G)
project.param("base_t", 22.0, "胴体の床の厚み", group=G)
project.param("top_t", 12.0, "首の台の厚み", group=G)
project.param("sh_z", 478.0, "肩の軸の高さ（股の中心から）", group=G)
project.param("sh_yf", 112.0, "肩ピッチモーターの前面の左右位置 ±", group=G)
project.param("sh_t", 7.0, "肩の側板の厚み", group=G)
project.param("neck_x", 6.0, "首の軸の前後位置", group=G)

COVER = dict(material="ASA", density=1.07, shell=2.0, infill=0.15)
LIGHT = "#e9ecef"
DARKC = "#4b5563"


def z_base(p):          # 胴体の床の下面・上面
    z = z_waist_ear(p) + p.ring_t + p.yaw_gap
    return z, z + p.base_t


def z_top(p):           # 首の台の下面・上面
    z = z_base(p)[1] + p.ext_L
    return z, z + p.top_t


def ext_pos(p):
    return [(sx * p.ext_x, sy * p.ext_y) for sx in (1, -1) for sy in (1, -1)]


@project.part(kind="purchased", mass_g=178.0, color="#b7bdc4", qty=4, desc="アルミフレーム 2020（溝幅 6）× 360mm、両端 M5 タップ（例: MISUMI HFS5-2020-360-TPW）")
def frame2020(p):
    return ext2020(p.ext_L)


IMU_X = 47.0


@project.part(color=GRAY, qty=1, desc="胴体の床（腰のフランジ → アルミフレーム 4 本）", **STRUCT)
def torso_base(p):
    z0, z1 = z_base(p)
    m = MOT["RS03"]
    X, Y = p.ext_x + 11.0, p.ext_y + 10.0
    A = [prism(rect_c(X, Y, 10.0), "z", z0, z1)]
    cuts = []
    f = 7.0
    # 肉抜き（床を残して上から）: 中央のハブから四隅へ X 形のリブを残す
    for sx in (-1, 1):
        cuts.append(prism([(sx * 24, 0), (sx * 60, 46), (sx * 60, -46)], "z", z0 + f, z1 + 1) - cyl(34 if sx > 0 else 40, "z", z0, z1 + 2))
    for sy in (-1, 1):
        cuts.append(prism([(0, sy * 30), (40, sy * 66), (-40, sy * 66)], "z", z0 + f, z1 + 1) - cyl(40, "z", z0, z1 + 2))
        cuts.append(box(-34, 34, *sorted((sy * 70, sy * 84)), z0 - 1, z1 + 1))      # 脚への配線の通り道
    for a in m.fl_a:                                               # 腰モーターのフランジへ M4×25（カラーを挟む）
        c = pol(m.fl_r, a + 90)
        cuts += [cyl(2.25, "z", z0 - 1, z1 + 1, c), cyl(4.1, "z", z0 + 7.7, z1 + 1, c)]
    for a in PINS:
        cuts.append(cyl(2.0 + p.fit_pin, "z", z0 - 1, z0 + 10, pol(m.pin_r, a + 90)))
    cuts.append(cyl(6.0, "z", z0 - 1, z1 + 1))
    for x, y in ext_pos(p):                                        # フレームの端へ M5×25（下から）
        cuts += [cyl(2.75, "z", z0 - 1, z1 + 1, (x, y)), cyl(4.9, "z", z0 - 1, z1 - 12.0, (x, y))]
    for sx in (-1, 1):                                             # IMU（前のくぼみの底。M2.5 タッピング ×4）
        for sy in (-1, 1):
            cuts.append(cyl(1.05, "z", z0 + 1.5, z1, (IMU_X + sx * 8.89, sy * 10.16)))
    return build(A, cuts)


# ------------------------------------------------------------ 電池と電装
BAY_Y, BAY_T, BAY_X0, BAY_X1 = 65.0, 2.8, -67.0, -4.0                 # 電池室の内幅の半分、壁、後ろの口、前の壁の内面
BAY_H = 184.0
PB_Z = 78.0                                                         # 電源基板の中心の高さ（床の上面から）。出力のコネクタは下向き
JT_X = -22.0                                                        # Jetson の中心（外形の中心ではなく、基板の穴の中心）の前後位置
SD_X, SD_Z = -25.0, 25.5                                             # サーボドライバの中心（電池室の左の壁。前後、床の上面からの高さ）
PN_X, PN_Z0, PN_Z1 = 46.0, 396.0 - 162.4, 472.0 - 162.4             # 前の電装パネル（裏面の x、床の上面からの高さ）


def z_bay(p):
    return z_base(p)[1] + 0.5


def z_deck(p):          # 棚の下面
    return z_bay(p) + BAY_H + 0.2


def boss_y(y0, y1, x, z, r=3.4):
    """左の壁から +y へ出る取付ボス（下は 45° で壁へ）"""
    return fuse(box(x - r, x + r, y0 - 0.5, y1, z - r, z + r), prism([(y0 - 0.5, z - r), (y1, z - r), (y0 - 0.5, z - r - (y1 - y0))], "x", x - r, x + r))


def boss_x(x0, x1, y, z, r=4.0):
    """前の壁から +x へ出る取付ボス（下は 45° で壁へ）"""
    return fuse(box(x0 - 0.5, x1, y - r, y + r, z - r, z + r), prism([(x0 - 0.5, z - r), (x1, z - r), (x0 - 0.5, z - r - (x1 - x0))], "y", y - r, y + r))


@project.part(color=DARKC, qty=1, desc="電池室（背中が口。前の壁に電源基板、左の壁にサーボドライバを付ける）", **STRUCT)
def core_box(p):
    zf = z_bay(p)
    H = BAY_H
    Y, t = BAY_Y, BAY_T
    A = [box(BAY_X0, 0, -Y - t, Y + t, zf, zf + 3.0), box(BAY_X1, 0, -Y - t, Y + t, zf, zf + H)]
    for s in (-1, 1):
        A.append(box(BAY_X0, 0, *sorted((s * Y, s * (Y + t))), zf, zf + H))
    A.append(box(BAY_X0 + 4, BAY_X1 + 1, -1.2, 1.2, zf, zf + 60))     # 2 本の電池の仕切り
    for sy in (-1, 1):
        for sz in (-1, 1):
            A.append(boss_x(0, 6.0, sy * 50.0, zf + PB_Z + sz * 40.0))
    cuts = []
    for sx in (-1, 1):                                             # サーボドライバ（左の壁の外、M2.5 タッピング ×4）
        for sz in (-1, 1):
            x, z = SD_X + sx * 14.0, zf + SD_Z + sz * 18.5
            A.append(boss_y(Y + t, Y + t + 3.0, x, z))
            cuts.append(cyl(1.05, "y", Y + 0.9, Y + t + 4, (x, z)))
    for sy in (-1, 1):
        for sz in (-1, 1):
            cuts.append(cyl(1.25, "x", -3, 7, (sy * 50.0, zf + PB_Z + sz * 40.0)))      # M3 タッピング
        for z in (26.0, 150.0):                                    # フレームの溝へ M5×8（T ナット）
            cuts.append(cyl(2.75, "y", *sorted((sy * 60, sy * 70)), (-p.ext_x, zf + z)))
        for i in range(4):                                         # 側面の通気と軽量化
            z0 = zf + 48 + 24 * i
            cuts.append(prism([(-38, z0), (-14, z0), (-14, z0 + 10), (-20, z0 + 16), (-32, z0 + 16), (-38, z0 + 10)], "y", *sorted((sy * 60, sy * 70))))
    cuts.append(prism([(-22, zf + H - 16), (22, zf + H - 16), (22, zf + H + 1), (-22, zf + H + 1)], "x", -10, 1))      # 電池の線を前へ
    for s in (-1, 1):                                              # 電源基板の裏の通気
        for z in (52.0, 78.0):
            y = s * 20
            cuts.append(prism([(y - 12, zf + z), (y + 12, zf + z), (y + 12, zf + z + 8), (y + 6, zf + z + 14), (y - 6, zf + z + 14), (y - 12, zf + z + 8)], "x", -10, 1))
    return build(A, cuts)


@project.part(color=DARKC, qty=1, desc="棚（Jetson を載せる。後ろのフレームの溝へ止め、前は電池室の壁に載る）", **STRUCT)
def deck(p):
    z0 = z_deck(p)
    X0, X1, Y = -p.ext_x - 9.0, 33.0, p.ext_y - 10.2
    A = [prism(rect_c2(X0, X1, -Y, Y, 6.0), "z", z0, z0 + 4.0)]
    cuts = []
    for s in (-1, 1):
        x = -p.ext_x
        A.append(box(x - 9, x + 10, *sorted((s * Y, s * (Y - 4.0))), z0, z0 + 24))
        for dx in (-9, 7):
            A.append(prism([(s * (Y - 4.0) + s * 0.1, z0 + 3), (s * (Y - 14), z0 + 3), (s * (Y - 4.0) + s * 0.1, z0 + 13)], "x", x + dx, x + dx + 3))
        A.append(box(-40, X1 - 6, *sorted((s * Y, s * (Y - 3.0))), z0, z0 + 10))      # 縁のリブ
        cuts.append(cyl(2.75, "y", *sorted((s * 40, s * 80)), (x, z0 + 17)))
        for sx in (-1, 1):                                         # Jetson の取付: M3 の長穴（穴位置の違いを吸収する）
            a, b = (JT_X + sx * 27.0, s * 41.5), (JT_X + sx * 35.5, s * 47.0)
            cuts += [cyl(1.75, "z", z0 - 1, z0 + 5, a), cyl(1.75, "z", z0 - 1, z0 + 5, b)]
            ux, uy = (b[0] - a[0]), (b[1] - a[1])
            h = math.hypot(ux, uy)
            nx, ny = -uy / h * 1.75, ux / h * 1.75
            cuts.append(prism([(a[0] + nx, a[1] + ny), (b[0] + nx, b[1] + ny), (b[0] - nx, b[1] - ny), (a[0] - nx, a[1] - ny)], "z", z0 - 1, z0 + 5))
        cuts.append(prism(rect_c2(*sorted((JT_X - 22, JT_X + 22)), *sorted((s * 8, s * 33)), 5), "z", z0 - 1, z0 + 5))     # 通気と配線
    cuts.append(prism(rect_c2(16, 28, -32, 32, 4), "z", z0 - 1, z0 + 5))
    return build(A, cuts)


@project.part(color=DARKC, qty=1, print_rotation=(0, -90, 0), desc="前の電装パネル（CAN ハブと DC-DC。前のフレームの溝へ止める）", **STRUCT)
def panel(p):
    zb = z_base(p)[1]
    z0, z1 = zb + PN_Z0, zb + PN_Z1
    x, Y = PN_X, p.ext_y - 10.2
    zc = (z0 + z1) / 2
    A = [prism(rect_c2(-Y, Y, z0, z1, 6.0), "x", x, x + 3.5)]
    cuts = []
    for s in (-1, 1):
        A.append(box(x, p.ext_x + 9.0, *sorted((s * Y, s * (Y - 4.0))), z0 + 8, z1 - 8))
        for z in (z0 + 8, zc - 1.5, z1 - 11):
            A.append(prism([(x + 3, s * (Y - 14)), (x + 3, s * (Y - 3.9)), (x + 13, s * (Y - 3.9))], "z", z, z + 3))
        for z in (zc - 16, zc + 16):
            cuts.append(cyl(2.75, "y", *sorted((s * 50, s * 80)), (p.ext_x, z)))
        for t in (-1, 1):
            A.append(cyl(3.6, "x", x + 3, x + 9.5, (s * 28.5, zc + t * 21.5)))       # CAN ハブ（M3 タッピング）
            cuts.append(cyl(1.25, "x", x + 1.2, x + 10, (s * 28.5, zc + t * 21.5)))
            cuts.append(cyl(2.25, "x", x - 1, x + 5, (s * 33.5, zc + t * 26)))        # DC-DC（裏側、M4）
        cuts.append(prism(rect_c2(*sorted((s * 41, s * 55)), zc - 20, zc + 20, 4), "x", x - 1, x + 5))      # 配線
    cuts.append(prism(rect_c2(-18, 18, zc - 13, zc + 13, 5), "x", x - 1, x + 5))
    return build(A, cuts)


# ------------------------------------------------------------ 肩の台・首の台
@project.part(color=ORANGE, qty=2, print_rotation=(-90, 0, 0), desc="肩の台（アルミフレームの横に付け、肩ピッチモーターの前面を止める。左右共通）", **STRUCT)
def shoulder_mount(p):
    """左側で作る。前後対称なので、右は 180° 回して使う"""
    m = MOT["RS06"]
    ya, yf = p.ext_y + 10.0, p.sh_yf
    yo = yf + p.sh_t
    zs = p.sh_z
    X = p.ext_x + 10.0
    A = [prism([(-X, zs - 40), (-X + 16, zs - 56), (X - 16, zs - 56), (X, zs - 40), (X, zs + 34), (X - 10, zs + 44), (-X + 10, zs + 44), (-X, zs + 34)], "y", yf, yo)]
    cuts = [cyl(26.6, "y", yf - 1, yo + 1, (0, zs))]
    for s in (-1, 1):
        x0, x1 = sorted((s * 46.0, s * X))
        A.append(box(x0, x1, ya + 0.2, yf + 0.5, zs - 40, zs + 34))
        A.append(box(*sorted((s * 48.0, s * (X - 6.5))), ya + 0.2, yf + 0.5, zs - 45, zs + 39))
        for z in (zs - 34.0, zs + 28.0):                            # フレームの溝へ M5×16（T ナット）
            c = (s * p.ext_x, z)
            cuts += [cyl(2.75, "y", ya - 1, yo + 1, c), cyl(5.0, "y", ya + 10.0, yo + 1, c)]
    for a in m.f_a:                                                # モーター前面の M3×10 ×8
        x, z = pol(m.f_r, a)
        cuts += [cyl(1.7, "y", yf - 1, yo + 1, (x, zs + z)), cyl(3.1, "y", yf + 3.8, yo + 1, (x, zs + z))]
    return build(A, cuts)


@project.part(color=GRAY, qty=1, print_rotation=(180, 0, 0), desc="首の台（フレームの上端、首ヨーサーボの受けと軸受 6806）", **STRUCT)
def torso_top(p):
    z0, z1 = z_top(p)
    X, Y = p.ext_x + 10.0, p.ext_y + 10.0
    xn = p.neck_x
    v = SV
    zs = z1 - 3.0 - 7.2 - 2.2 - v["horn"]                           # 首ヨーサーボ（軸 = 上向き）の中心の高さ
    A = [prism(rect_c(X, Y, 10.0), "z", z0, z1)]
    # サーボの受け: 根元側を囲む袋（台の下へ出す）
    bx0, bx1 = xn - v["dead"] - 0.2 - 4.0, xn - 15.0
    A.append(box(bx0, bx1, -v["hy"] - 4.2, v["hy"] + 4.2, zs - v["hz"] - 0.2 - 4.0, z0 + 1))
    cuts = []
    c = 0.2
    cuts.append(box(xn - v["dead"] - c, xn + v["free"] + 0.6, -v["hy"] - c, v["hy"] + c, zs - v["hz"] - c, zs + v["hz"] + c))
    d0, d1, hy, hz = v["bump"]
    cuts.append(box(xn - d1 - c, xn - 10, -hy - c, hy + c, zs - hz - c, zs))
    cuts.append(box(xn - 18.5, xn - 10.8, -10.2, 10.2, zs - 60, zs - v["hz"]))          # サーボのコネクタの口
    cuts.append(cyl(BRG["6806"][1] / 2 + p.fit_o, "z", z1 - 7.2, z1 + 1, (xn, 0)))
    cuts.append(cyl(BRG["6806"][1] / 2 - 2.2, "z", zs, z1 + 1, (xn, 0)))
    for s in (-1, 1):                                              # サーボのケースねじ M2（上から・下から）
        cuts += [cyl(1.1, "z", zs + v["hz"] - 1, z1 + 1, (xn - v["scr_drv"], s * v["scr_y"])), cyl(2.4, "z", zs + v["hz"] + 3.0, z1 + 1, (xn - v["scr_drv"], s * v["scr_y"]))]
        cuts.append(cyl(1.1, "z", zs - v["hz"] - 8, zs - v["hz"] + 1, (xn - v["scr_idl"], s * v["scr_y"])))
    for x, y in ext_pos(p):                                        # フレームの端へ M5×16
        cuts += [cyl(2.75, "z", z0 - 1, z1 + 1, (x, y)), cyl(4.9, "z", z1 - 5.5, z1 + 1, (x, y))]
    for s in (-1, 1):                                              # 肉抜き・配線
        cuts.append(prism([(-40, s * 34), (40, s * 34), (40, s * 58), (34, s * 64), (-34, s * 64), (-40, s * 58)], "z", z0 - 1, z1 + 1))
    cuts.append(prism(rect_c2(32, 52, -24, 24, 6), "z", z0 - 1, z1 + 1))
    for sx in (-1, 1):                                             # 外装の上のふちを止める M3 タッピング
        for sy in (-1, 1):
            cuts.append(cyl(1.25, "z", z1 - 9, z1 + 1, (sx * 60.0, sy * 32.0)))
    return build(A, cuts)


def M_neck_yaw(p):      # サーボ J 座標 → 骨盤座標
    z1 = z_top(p)[1]
    return T(p.neck_x, 0, z1 - 3.0 - 7.2 - 2.2 - SV["horn"])


def M_shoulder_pitch(p):
    return frame((0, p.sh_yf, p.sh_z), (-1, 0, 0), (0, 0, 1), (0, 1, 0))


# ------------------------------------------------------------ 外装（ASA）。アルミフレームの側面の溝へ、横から M5 で止める
CV_Y, CV_T, CV_SPLIT_F, CV_SPLIT_B = 91.0, 2.6, 338.0, 352.0          # 側面の外側、肉厚、前・後ろの上下の継ぎ目の高さ
CV_Z0, CV_N = 142.0, 418.0                                          # 下の端、肩の下の V 形の切り欠きの高さ
FRONT = [(CV_Z0, 88.0, 60.0), (300.0, 99.0, 52.0), (440.0, 108.0, 48.0), (537.4, 86.0, 60.0)]      # (高さ, 前の面の x, 前の面の半幅)
BACK = [(CV_Z0, 80.0, 62.0), (352.0, 86.0, 56.0), (460.0, 86.0, 56.0), (537.4, 78.0, 62.0)]


def cv_sec(tab, z):
    """高さ z での (前の面の x, 半幅)。表を直線でつなぐ"""
    for (za, xa, ya), (zb, xb, yb) in zip(tab, tab[1:]):
        if z <= zb + 1e-9:
            t = (z - za) / (zb - za)
            return xa + t * (xb - xa), ya + t * (yb - ya)
    return tab[-1][1:]


def cv_poly(tab, z, d=0.0, open_=0.0):
    xf, yf = cv_sec(tab, z)
    P = [(0.2, -CV_Y), (71.0, -CV_Y), (xf, -yf), (xf, yf), (71.0, CV_Y), (0.2, CV_Y)]
    return inset(P, [d, d, d, d, d, -open_]) if (d or open_) else P


def cv_solid(tab, z0, z1, d=0.0, open_=0.0):
    zs = [z0] + [t[0] for t in tab if z0 + 0.5 < t[0] < z1 - 0.5] + [z1]
    return stack([(z, cv_poly(tab, z, d, open_)) for z in zs])


def notch_poly(top):
    """肩の下の V 形の切り欠き（x, z）。肩の台（x ≤ 67）と、腕の付け根をよける"""
    return [(-1, CV_N - 67.4 - 1.0), (67.4, CV_N), (67.4, top), (-1, top)]


def slots(zc, ys, w, h, x0=40.0, x1=130.0, up=1):
    """縦長の通気口（上は 45° の山形）"""
    out = []
    for y in ys:
        out.append(prism([(y - w / 2, zc - h / 2), (y + w / 2, zc - h / 2), (y + w / 2, zc + h / 2 - w / 2), (y, zc + h / 2), (y - w / 2, zc + h / 2 - w / 2)] if up > 0 else
                         [(y - w / 2, zc + h / 2), (y + w / 2, zc + h / 2), (y + w / 2, zc - h / 2 + w / 2), (y, zc - h / 2), (y - w / 2, zc - h / 2 + w / 2)], "x", x0, x1))
    return out


def side_screws(zs, r=2.75):
    return [cyl(r, "y", -100, 100, (57.0, z)) for z in zs]


BK = np.diag([-1.0, 1.0, 1.0, 1.0])


def tongue(tab, zj, up=1):
    """継ぎ目のさね（相手の内側へ 5mm 入る、厚み 1.4）。up = 伸びる向き"""
    g, t = 0.25, 1.4
    a, b = (zj - 8.0, zj + 5.0) if up > 0 else (zj - 5.0, zj + 8.0)
    ring = cv_solid(tab, a, b, CV_T + g) - cv_solid(tab, a - 0.01, b + 0.01, CV_T + g + t, 5.0)
    base = cv_solid(tab, zj - 6.0, zj, CV_T - 0.2) if up > 0 else cv_solid(tab, zj, zj + 6.0, CV_T - 0.2)
    sl = stack([(zj - 6.0, cv_poly(tab, zj - 6.0, CV_T - 0.1, 5.0)), (zj - 6.0 + g + t + 0.1, cv_poly(tab, zj - 4.0, CV_T + g + t, 5.0)), (zj + 0.01, cv_poly(tab, zj, CV_T + g + t, 5.0))]) if up > 0 else None
    return fuse(ring & box(68, 200, -200, 200, zj - 0.5, b), (base - sl) & box(68, 200, -200, 200, zj - 6.0, zj))      # フレームより前だけ


@project.part(color=LIGHT, qty=1, desc="前の外装・下（お腹。M5 ×4 を横から）", **COVER)
def cover_front_lower(p):
    z0, z1 = CV_Z0, CV_SPLIT_F
    s = cv_solid(FRONT, z0, z1) - cv_solid(FRONT, z0 - 0.01, z1 + 0.01, CV_T, 5.0)
    s = fuse(s, tongue(FRONT, z1))
    cuts = side_screws((190.0, 310.0)) + slots(212.0, (-33, -22, -11, 0, 11, 22, 33), 5.0, 60.0)
    return s.cut(*cuts).clean()


@project.part(color=LIGHT, qty=1, print_rotation=(180, 0, 0), desc="前の外装・上（胸。M5 ×2 を横から、M3 ×2 を上から）", **COVER)
def cover_front_upper(p):
    z0, z1 = CV_SPLIT_F, FRONT[-1][0]
    ti = z1 - 2.4
    s = cv_solid(FRONT, z0, z1) - cv_solid(FRONT, z0 - 0.01, ti, CV_T, 5.0)
    cuts = [prism(notch_poly(z1 + 2), "y", -120, 120) & box(-5, 67.4, -120, 120, 300, ti - 0.2), box(-5, 54.0, -120, 120, ti - 1, z1 + 1)]
    for y0, y1 in ((-120, -70), (70, 120)):                        # 肩の台の上をよける
        cuts.append(box(-5, 67.4, y0, y1, CV_N, z1 + 1))
    cuts += side_screws((384.0,)) + [cyl(1.7, "z", z1 - 5, z1 + 1, (60.0, sy * 32.0)) for sy in (-1, 1)]
    return s.cut(*cuts).clean()


def back_cover(p, z0, z1, cuts, top=None, tong=False):
    s = cv_solid(BACK, z0, z1) - cv_solid(BACK, z0 - 0.01, z1 + 0.01 if top is None else top, CV_T, 5.0)
    if tong:
        s = fuse(s, tongue(BACK, z1))
    return mv(s.cut(*cuts).clean(), Rz(180))


@project.part(color=LIGHT, qty=1, desc="背中の外装・下（電池のふた。M5 つまみねじ ×4 で外せる）", **COVER)
def cover_back_lower(p):
    z0, z1 = CV_Z0, CV_SPLIT_B
    return back_cover(p, z0, z1, side_screws((190.0, 320.0)) + slots(225.0, (-30, -18, -6, 6, 18, 30), 5.0, 50.0))


ESTOP_Z = 452.0


@project.part(color=LIGHT, qty=1, print_rotation=(180, 0, 0), desc="背中の外装・上（非常停止ボタンと排気口。M5 ×2 を横から、M3 ×2 を上から）", **COVER)
def cover_back_upper(p):
    z0, z1 = CV_SPLIT_B, BACK[-1][0]
    ti = z1 - 2.4
    cuts = [prism(notch_poly(z1 + 2), "y", -120, 120) & box(-5, 67.4, -120, 120, 300, ti - 0.2), box(-5, 54.0, -120, 120, ti - 1, z1 + 1)]
    for y0, y1 in ((-120, -70), (70, 120)):
        cuts.append(box(-5, 67.4, y0, y1, CV_N, z1 + 1))
    cuts += side_screws((384.0,)) + [cyl(1.7, "z", z1 - 5, z1 + 1, (60.0, sy * 32.0)) for sy in (-1, 1)]
    cuts.append(bore(8.2, "x", 60, 120, (0, ESTOP_Z), "-z"))
    cuts += slots(394.0, (-36, -24, -12, 0, 12, 24, 36), 5.0, 46.0, up=-1)
    return back_cover(p, z0, z1, cuts, top=ti)


# ------------------------------------------------------------ 配置
def M_torso(p, q=0.0):
    return Rz(q)


def torso_insts(p, q=0.0, base=np.eye(4), covers=True):
    """腰ヨー角 q [度]。戻り値は骨盤座標"""
    I = np.eye(4)
    W = Rz(q)
    z0, z1 = z_base(p)
    m = MOT["RS03"]
    ze = z_waist_ear(p)
    out = []
    for name, part, M, link in motor_insts("waist", "RS03", M_waist(p), "base", "torso", T(0, 0, ze), 90.0, (90.0, 270.0)):
        out.append((name, part, M, link))
    out += [("waist_brg", "brg6812", T(0, 0, ze + p.ring_t - 10.1), "base"),
            ("waist_collar", "yaw_collar", T(0, 0, ze + m.fz), "torso"),
            ("torso_base", "torso_base", I, "torso"), ("core_box", "core_box", I, "torso"), ("deck", "deck", I, "torso"), ("panel", "panel", I, "torso"),
            ("sm_L", "shoulder_mount", I, "torso"), ("sm_R", "shoulder_mount", Rz(180), "torso"), ("torso_top", "torso_top", I, "torso"),
            ("imu", "imu", T(IMU_X, 0, z0 + 7.1), "torso")]
    out += [(f"frame{i}", "frame2020", T(x, y, z1), "torso") for i, (x, y) in enumerate(ext_pos(p))]
    zf = z_bay(p)
    for i, s in enumerate((1, -1)):
        out.append((f"battery{i}", "battery", T(-35.7, s * 32.8, zf + 3.6 + 85.0), "torso"))
    out.append(("power_board", "power_board", frame((6.0, 0, zf + PB_Z), (0, -1, 0), (0, 0, -1), (1, 0, 0)), "torso"))
    out.append(("jetson", "jetson", frame((JT_X, 0, z_deck(p) + 4.05), (0, -1, 0), (1, 0, 0), (0, 0, 1)), "torso"))
    out.append(("servo_drv", "servo_drv", frame((SD_X, BAY_Y + BAY_T + 3.05, zf + SD_Z), (0, 0, 1), (1, 0, 0), (0, 1, 0)), "torso"))
    zc = z1 + (PN_Z0 + PN_Z1) / 2
    out.append(("can_hub", "can_hub", frame((PN_X + 9.55, 0, zc), (0, 1, 0), (0, 0, 1), (1, 0, 0)), "torso"))
    out.append(("dcdc", "dcdc", frame((PN_X - 0.05, 0, zc), (0, -1, 0), (0, 0, 1), (-1, 0, 0)), "torso"))
    if covers:
        out += [(n, n, I, "torso") for n in ("cover_front_lower", "cover_front_upper", "cover_back_lower", "cover_back_upper")]
        out.append(("estop", "estop", T(-cv_sec(BACK, ESTOP_Z)[0] - 0.05, 0, ESTOP_Z), "torso"))
    return [Inst(n, pt, base @ (W if lk == "torso" else I) @ M, lk) for n, pt, M, lk in out]
