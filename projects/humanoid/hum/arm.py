"""腕（左腕の座標で作り、右は左右反転）とグリッパ。

  A1 肩ピッチ … 原点 = 肩の中心（ピッチ・ロール・ヨーが 1 点で交わる）
  A2 肩ロール / A3 上腕（肩ヨー） … 原点 = 肩の中心
  A4 前腕     … 原点 = ひじの軸
  A5 手首     … 原点 = 手首モーターのフランジ面の中心
"""
from .base import *                     # noqa: F401,F403
from .base import math, np
from .hw import BRG, MOT, PINS, SV
from .kit import CLR, HEAD, K02, K06, NUT, flange_cuts, head_relief, nut, pivot, plate_cuts, yoke
from .leg import BLUE, GREEN, HANDED, MIR_E, MIR_X, ORANGE, STRUCT, TEAL, TO_YM, motor_insts, window
from .torso import M_shoulder_pitch

G = "腕"
project.param("arm_y", 170.0, "肩の中心の左右位置 ±", group=G)
project.param("L_uarm", 250.0, "上腕の長さ（肩の中心→ひじの軸）", group=G)
project.param("L_farm", 210.0, "前腕の長さ（ひじの軸→手首モーターのフランジ面）", group=G)
project.param("ua_o", 43.2, "上腕の八角筒の外側（中心から面まで）", group=G)
project.param("ua_i", 39.8, "上腕の八角筒の内側（RS02 が入る）", group=G)
project.param("ua_split", 178.0, "上腕の上下の継ぎ目（肩の中心から）", group=G)
project.param("fa_o", 27.0, "前腕の八角筒の外側", group=G)
project.param("fa_i", 23.6, "前腕の八角筒の内側（RS05 が入る）", group=G)


def M_sh_roll(p):       # A1。コネクタは上下（上だけ使う）
    return frame((K06.x0, 0, 0), (0, -1, 0), (0, 0, -1), (1, 0, 0))


def z_uyaw(p):          # 上腕座標での、肩ヨーモーター（RS02）の前面の高さ
    return -K06.Rout - MOT["RS02"].fz


def M_sh_yaw(p):        # A3（出力は上向き）。コネクタは前後
    return frame((0, 0, z_uyaw(p)), (1, 0, 0), (0, 1, 0), (0, 0, 1))


def M_elbow(p):         # A3
    return frame((0, K02.x0, -p.L_uarm), (0, 0, 1), (1, 0, 0), (0, 1, 0))


def M_wrist(p):         # A4（出力は下向き）
    return frame((0, 0, -p.L_farm), (1, 0, 0), (0, -1, 0), (0, 0, -1))


@project.part(color=ORANGE, desc="肩ブラケット（肩ピッチのフランジ → ロールモーターの受け板）", print_rotation=(0, -90, 0), **STRUCT)
def shoulder_bracket(p):
    k, X = K06, K06.x0
    yf = p.sh_yf + MOT["RS06"].fz - p.arm_y
    yi = p.sh_yf + p.sh_t + 1.5 - p.arm_y
    x0, x1 = X + k.z_plate, X - k.m.L
    xf = 28.0
    A = [cyl(k.Rd, "x", x0, x1),
         prism([(yi, -26), (yi, 30), (yi + 10, 41), (-18, 41), (0, 20), (0, -20), (-38.5, -23)], "x", x0, xf)]
    boss = cyl(18.0, "y", yf, yi + 1)
    fill = box(x0, -6, yf, yi + 1, -12.7, 12.7) & cyl(25.5, "y", yf - 1, yi + 2)
    A += [boss, fill]
    MR = M_sh_roll(p)
    cuts = [mv(c, MR) for c in plate_cuts(k, None, notches=(270.0,), notch_w=11.0)]
    cuts.append(cyl(41.4, "x", x1, xf + 5))
    MP = frame((0, p.sh_yf - p.arm_y, 0), (-1, 0, 0), (0, 0, 1), (0, 1, 0))
    m = MOT["RS06"]
    cuts += [mv(c, MP) for c in flange_cuts("RS06", m.fz, 20.0, "-x", under=9.5, rho=-90.0)]
    for a in m.fl_a:
        x, z = pol(m.fl_r, a - 90.0)
        if -x < x1 + 4:
            cuts.append(cyl(2.0, "y", 20, 60, (-x, z)))
    for a in m.f_a:                                                # ロールモーターの耳の逃げ
        c = pol(m.f_r, a)
        cuts.append(cyl(3.5, "x", x1 - 0.1, xf + 5, c))
    yh = yf + 9.5
    cuts.append(prism([(-15.8, yh), (3.0, yh), (14, yh + 11), (14, -22), (-15.8, -22)], "z", -14.8, 14.8))      # 工具の空間
    return build(A, cuts)


@project.part(color=BLUE, qty=2, print_rotation=(90, 0, 0), desc="肩の U（肩ロール → 上腕のヨーモーター。左右共通）", **STRUCT)
def yoke_shoulder(p):
    k = K06
    zi, zo = -k.Rin, -k.Rout
    m = MOT["RS02"]
    cuts = []
    for a in m.fl_a:                                               # ヨーモーターのフランジへ M4×10
        c = pol(m.fl_r, a + 90)
        cuts += [cyl(2.25, "z", zo - 1, zi + 1, c), bore(4.0, "z", zi - 4.4, zi + 1, c, "+y")]
    for a in PINS:
        cuts.append(cyl(2.0 + p.fit_pin, "z", zo - 1, zo + 4, pol(m.pin_r, a + 90)))
    return yoke(k, cuts, under=5.0, ztop=24.0)


@project.part(name="pivot_shoulder", color=ORANGE, qty=2, print_rotation=(0, -90, 0), desc="肩ロールの軸受ピン（中空）", **STRUCT)
def pivot_shoulder(p):
    return pivot(K06)


@project.part(color=BLUE, qty=2, print_rotation=(180, 0, 0), desc="上腕上（肩ヨーモーターを収める八角筒。左右共通）", **STRUCT)
def uarm_upper(p):
    ze, zb = z_uyaw(p), -p.ua_split
    zt = ze + 3.5
    m = MOT["RS02"]
    A = [prism(octagon(p.ua_o), "z", zb, zt)]
    cuts = [prism(octagon(p.ua_i), "z", zb - 1, ze), cyl(22.1, "z", ze - 1, zt + 1)]
    for a in m.f_a:                                                # M3 皿ねじ ×9
        c = pol(m.f_r, a)
        cuts += [cyl(1.7, "z", ze - 1, zt + 1, c), Pos(c[0], c[1], zt - 0.85) * Cone(1.7, 3.4, 1.8)]
    cuts.append(Pos(0, 0, zb - 0.01) * extrude(Polygon(*octagon(p.ua_i + 2.6), align=None), 2.6, taper=45))
    for a in (0, 180):                                             # コネクタの窓（前後）
        cuts.append(window(a, 28, ze - 62, ze - 24, r0=25, r1=60))
    for a in (90, 270):
        cuts.append(window(a, 24, ze - 84, ze - 46, r0=25, r1=60))
    zs = zb + 11.0
    for i in range(4):
        cuts.append(mv(cyl(2.25, "x", 30, 60, (0, zs)), Rz(45 + 90 * i)))
    return build(A, cuts)


@project.part(color=BLUE, qty=1, print_rotation=(180, 0, 0), desc="上腕下（上の筒への差し込み＋ひじモーターの受け板）", **STRUCT)
def uarm_lower(p):
    k = K02
    zk, zs = -p.L_uarm, -p.ua_split
    L = 24.0
    a = p.ua_i - 0.25
    y0, y1, yl = k.x0 + k.z_plate, k.x0 - k.m.L, k.x0 - 0.6
    A = [prism(octagon(a), "z", zs - 0.5, zs + L),
         Pos(0, 0, zs - 2.6) * extrude(Polygon(*octagon(p.ua_o), align=None), 2.7, taper=45),
         prism(octagon(p.ua_o), "z", zs - 4.0, zs - 2.5)]
    neck = [(18, zs - 3), (-30, zs - 3), (-32, zk + 22), (17, zk + 26), (18, zk + 40)]
    A.append(prism(neck, "y", y0, yl))
    q = k.Rd / math.sqrt(2)
    A.append(prism([(18, zk + 2 * q - 18), (q, zk + q), (0, zk), (0, zk + 30)], "y", y0, y1))
    A.append(cyl(k.Rd, "y", y0, y1, (0, zk)))
    MK = M_elbow(p)
    cuts = [mv(c, MK) for c in plate_cuts(k, "-x", notches=())]
    cuts.append(cyl(k.m.R + 0.35, "y", y1, yl + 5, (0, zk)))
    ai = a - 5.0
    zt = zs + L
    cuts.append(prism(octagon(ai), "z", zt - 4, zt + 1))
    cuts.append(Pos(0, 0, zt - 4 + 0.01) * Rot(180, 0, 0) * extrude(Polygon(*octagon(ai), align=None), 33.4, taper=45))
    yc = k.x0 + sum(k.m.conn_z) / 2
    cuts.append(box(-14.0, 14.0, yc - 6, yc + 9.0, zk + k.m.conn_r - 8, zt - 28))      # ひじのコネクタへ下りる通り道
    zm = zs + 11.0
    for i in range(4):                                             # M4×12 ＋ナット
        cuts.append(mv(cyl(2.25, "x", 20, 60, (0, zm)), Rz(45 + 90 * i)))
        cuts.append(mv(nut(7.3, "x", 14, a - 6.0, (0, zm), "-z"), Rz(45 + 90 * i)))
    s = build(A, cuts)
    return s


FA_PITCH = [(sx * 16.0, sy * 24.0) for sx in (-1, 1) for sy in (-1, 1)]     # 前腕を止める M4（U の X, Y）


@project.part(color=BLUE, qty=2, print_rotation=(90, 0, 0), desc="ひじの U（ひじ → 前腕。左右共通）", **STRUCT)
def yoke_elbow(p):
    k = K02
    zi, zo = -k.Rin, -k.Rout
    cuts = []
    for x, y in FA_PITCH:
        cuts += [cyl(2.25, "z", zo - 1, zi + 1, (x, y)), bore(4.0, "z", zi - 4.4, zi + 1, (x, y), "+y")]
    cuts.append(bore(8.0, "z", zo - 1, zi + 1, (0, 0), "+y"))
    return yoke(k, cuts, under=4.5, ztop=21.0)


@project.part(color=GREEN, qty=2, print_rotation=(0, 0, 0), desc="前腕（ひじの U の下。手首モーター RS05 を収める八角筒。左右共通）", **STRUCT)
def forearm(p):
    m = MOT["RS05"]
    zt = -K02.Rout
    zf = -p.L_farm                                                 # RS05 の前面（= フランジ面）
    ze = zf - 3.5
    ao, ai = p.fa_o, p.fa_i
    A = [prism(octagon(ao), "z", ze, zt)]
    flx, fly = 31.0, 24.5                                          # 上のつば（x = 前後、y = 左右）
    A.append(prism(rect_c(flx, fly, 5.0), "z", zt - 7.0, zt))
    A.append(frustum(octagon(ao - 0.2, -22.5), zt - 18.0, rect_c(flx, fly, 5.0), zt - 6.9))
    cuts = [prism(octagon(ai), "z", zf, zt + 1), cyl(18.0, "z", ze - 1, zf + 1)]
    for a in m.f_a:                                                # RS05 の前面へ M3 皿ねじ ×8
        c = pol(m.f_r, a)
        cuts += [cyl(1.7, "z", ze - 1, zf + 1, c), Pos(c[0], c[1], ze + 0.85) * Rot(180, 0, 0) * Cone(1.7, 3.4, 1.8)]
    for x, y in FA_PITCH:                                          # U の座標 (X=左右, Y=後ろ) → 前腕
        c = (-y, x)
        cuts += [cyl(2.25, "z", zt - 30, zt + 1, c), box(*sorted((c[0] - math.copysign(4.4, c[0]), c[0] + math.copysign(12, c[0]))), c[1] - 3.65, c[1] + 3.65, zt - 30, zt - 5.0)]
    cuts.append(window(180, 18, zf + 26, zt - 32, r0=12, r1=40, up=1))       # 手首のコネクタと配線（後ろ）
    for a in (0, 90, 270):
        cuts.append(window(a, 13, zf + 58, zt - 34, r0=12, r1=40, up=1))
    return build(A, cuts)


# ------------------------------------------------------------ グリッパ（STS3215、片側の爪が開閉）
WD_Z = -4.5                                                        # 手首の座の下の面
GR_A = -52.0                                                       # 爪の軸の高さ（フランジ面から）
GR_T = -140.0                                                      # 爪先
GR_X = -10.8                                                       # 動く爪の内面。固定側との間に 2mm のゴムを 1 枚ずつ貼る
PAD = 2.0


def M_grip(p):          # A5: サーボ J 座標。軸 = y、自由側 = 下
    return frame((0, 0, GR_A), (0, 0, -1), (1, 0, 0), (0, -1, 0))


FLIP = frame((0, 0, 0), (1, 0, 0), (0, -1, 0), (0, 0, -1))


@project.part(color=ORANGE, qty=2, desc="手首の座（RS05 のフランジと手のひらの間、厚み 4.5mm。左右共通）", **STRUCT)
def wrist_disc(p):
    s = cyl(16.2, "z", WD_Z, 0)
    cuts = [mv(q, FLIP) for q in flange_cuts("RS05", 0.0, -WD_Z, None, under=None, rho=90.0, center=True, pin_dep=1.0 - WD_Z)]
    return s.cut(*cuts).clean()


@project.part(color=TEAL, qty=2, print_rotation=(180, 0, 0), desc="手のひらと固定側の爪（サーボを先端側から差し込む。左右共通）", **STRUCT)
def palm(p):
    v = SV
    c = 0.2
    hy, hz = v["hy"] + c, v["hz"] + c
    z1 = WD_Z
    z2 = GR_A + v["dead"] + c                                      # サーボの根元側の端
    xo, xi = -22.5, GR_X - 2 * PAD                                 # 固定側の爪の外面・内面
    A = [prism(octagon(26.5), "z", z2 - 0.1, z1)]
    zb = GR_A + 19.0
    A.append(box(-hy - 5.0, hy + 4.0, -hz - 4.0, hz + 4.0, zb, z2 + 0.1))
    A.append(prism([(-hy - 5.0, z2), (-hy - 5.0, GR_A + 6), (xo, GR_A - 4), (xo, GR_T + 22), (-17.5, GR_T), (xi, GR_T), (xi, GR_A - 2), (-hy, GR_A), (-hy, z2)], "y", -14.0, 14.0))
    cuts = [box(-hy, hy, -hz, hz, GR_A - 15.0, z2)]
    d0, d1, bh, bz = v["bump"]
    cuts.append(box(-bh - c, bh + c, hz - 0.5, bz + c, GR_A - 5, GR_A + d1 + c))     # 補助側の出っ張り（+y 側）
    m = MOT["RS05"]
    for a in m.fl_a:                                               # 手首のフランジへ M4×14（座を挟む。頭は袋の底に沈める。ねじの深さは 3.5mm までなので、頭の下の厚みを合わせて 10.8mm にする）
        c2 = pol(m.fl_r, a + 90)
        cuts += [cyl(2.25, "z", z2 - 1, z1 + 1, c2), cyl(4.0, "z", z2 - 1, -10.8, c2)]
    for s in (-1, 1):
        for q in (-1, 1):
            zz = GR_A + (v["scr_drv"] if s < 0 else v["scr_idl"])
            cuts.append(cyl(1.1, "y", *sorted((s * (hz - 1), s * (hz + 6))), (q * v["scr_y"], zz)))
    cuts.append(box(-9.8, 9.8, *sorted((hz - 1, hz + 6)), GR_A + 10.0, GR_A + 17.8))     # コネクタの窓（補助側）
    return build(A, cuts)


@project.part(color=ORANGE, qty=2, print_rotation=(0, -90, 0), desc="動く側の爪（サーボのホーン両面で支える。左右共通）", **STRUCT)
def jaw(p):
    """A5 座標、閉じた状態。内面（x = GR_X）をベッドにして印刷"""
    v = SV
    za, x0 = GR_A, GR_X
    yi = v["horn"] + 0.2
    yo = yi + 4.0
    A, cuts = [], []
    for s in (-1, 1):
        arm = [(x0, za + 6.0), (x0, za - 22), (15, za - 22), (15, za - 6), (9.6, za + 5.3), (7.7, za + 7.8), (3.0, za + 10.6), (-5.5, za + 10.6)]      # 上は 70° 開いてもサーボのプラグに当たらない丸み
        A.append(prism(arm, "y", *sorted((s * yi, s * yo))))
        for qx in (-1, 1):
            for qz in (-1, 1):
                cuts.append(cyl(1.7, "y", *sorted((s * (yi - 1), s * (yo + 1))), (qx * v["pcd"], za + qz * v["pcd"])))
        cuts.append(bore(3.6, "y", *sorted((s * (yi - 1), s * (yo + 1))), (0, za), "+x"))
    body = prism([(x0, za - 17.5), (15, za - 17.5), (15, za - 26), (4, GR_T + 10), (-3, GR_T), (x0, GR_T)], "y", -yo, yo)
    plan = [(-yo, za - 10), (-yo, za - 24), (-14, za - 44), (-14, GR_T - 1), (14, GR_T - 1), (14, za - 44), (yo, za - 24), (yo, za - 10)]
    A.append(body & prism(plan, "x", -60, 60))
    return build(A, cuts)


@project.part(kind="purchased", mass_g=3.0, color="#2a2a2a", qty=4, desc="爪のすべり止め（ゴムシート 2mm、28×46）")
def grip_pad(p):
    return box(0, PAD, -14, 14, GR_T, GR_T + 46)


# ------------------------------------------------------------ 配置
ARM_J = ("sh_pitch", "sh_roll", "sh_yaw", "elbow", "wrist", "grip")
Y_ELB = frame((0, 0, 0), (0, 1, 0), (-1, 0, 0), (0, 0, 1))


def arm_frames(p, q):
    """左腕の各リンクの座標（胴体座標で）。q = (肩ピッチ, 肩ロール, 肩ヨー, ひじ, 手首, 爪の開き) [度]"""
    A1 = T(0, p.arm_y, p.sh_z) @ Ry(q[0])
    A2 = A1 @ Rx(q[1])
    A3 = A2 @ Rz(q[2])
    A4 = A3 @ T(0, 0, -p.L_uarm) @ Ry(q[3])
    A5 = A4 @ T(0, 0, -p.L_farm) @ Rz(q[4])
    A6 = A5 @ T(0, 0, GR_A) @ Ry(-q[5]) @ T(0, 0, -GR_A)
    return [np.eye(4), A1, A2, A3, A4, A5, A6]


def arm_parts(p):
    I = np.eye(4)
    D = T(0, -p.arm_y, -p.sh_z)
    P = []
    MP = M_shoulder_pitch(p)
    P += motor_insts("sh_pitch", "RS06", MP, 0, 1, D @ MP, -90.0, (270.0,))
    P += [("sh_bracket", "shoulder_bracket", I, 1)]
    MR = M_sh_roll(p)
    P += motor_insts("sh_roll", "RS06", MR, 1, 2, T(K06.x0, 0, 0) @ TO_YM, 0.0, (270.0,))
    P += [("sh_yoke", "yoke_shoulder", I, 2), ("sh_pivot", "pivot_shoulder", I, 2), ("sh_roll_brg", "brg6804", T(K06.x0 + K06.z_plate + 0.1, 0, 0) @ TO_YM, 1)]
    P += motor_insts("sh_yaw", "RS02", M_sh_yaw(p), 3, 2, T(0, 0, z_uyaw(p)), 90.0, (0.0, 180.0))
    P += [("uarm_upper", "uarm_upper", I, 3), ("uarm_lower", "uarm_lower", I, 3)]
    ME = M_elbow(p)
    P += motor_insts("elbow", "RS02", ME, 3, 4, Y_ELB @ T(K02.x0, 0, 0) @ TO_YM)
    P += [("el_yoke", "yoke_elbow", Y_ELB, 4), ("el_pivot", "pivot_small", Y_ELB, 4),
          ("el_brg", "brg6804", T(0, 0, -p.L_uarm) @ Y_ELB @ T(K02.x0 + K02.z_plate + 0.1, 0, 0) @ TO_YM, 3), ("forearm", "forearm", I, 4)]
    P += motor_insts("wrist", "RS05", M_wrist(p), 4, 5, FLIP, 90.0)
    P += [("wrist_disc", "wrist_disc", I, 5), ("palm", "palm", I, 5), ("grip_servo", "sts3215", M_grip(p), 5), ("grip_plug", "sts_plug", M_grip(p), 5),
          ("pad_f", "grip_pad", T(GR_X - 2 * PAD, 0, 0), 5), ("pad_m", "grip_pad", T(GR_X - PAD, 0, 0), 6), ("jaw", "jaw", I, 6)]
    return P


HANDED |= {"shoulder_bracket", "uarm_lower"}
for _h in ("shoulder_bracket", "uarm_lower"):
    project.mirrored(_h, _h + "_R")
MIR_E["sts3215"] = np.diag([1.0, -1.0, 1.0, 1.0])
# グリッパは左右とも同じ向きの実物を使う（サーボの駆動側が、左手は右、右手も右を向く）ので、右手は A5 以降を反転しない
NO_MIRROR = {5, 6}


def arm_insts(p, q, side, base=np.eye(4)):
    """q = その腕の関節角 [度]（URDF の符号: 肩ロール・ヨー・手首は左右とも +x, +z まわり）"""
    S = S_Y
    ql = q if side == "L" else (q[0], -q[1], -q[2], q[3], -q[4], q[5])
    F = arm_frames(p, ql)
    out = []
    for name, part, M, link in arm_parts(p):
        if side == "L":
            W = F[link] @ M
        elif link in NO_MIRROR:
            W = (S @ F[link] @ S) @ M
        else:
            W = S @ F[link] @ M @ MIR_E.get(part, MIR_X if part.endswith("_out") else S)
            if part in HANDED:
                part = part + "_R"
        out.append(Inst(f"{side}_{name}", part, base @ W, f"{side}a{link}"))
    return out
