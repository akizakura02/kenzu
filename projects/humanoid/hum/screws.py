"""ねじ・ナット・ピン（市販品）を実物の長さで置く。

置いてあるので、穴の位置や頭の座がずれていれば、姿勢ごとの干渉検査で必ず引っかかる。
ねじ山がかみ合う相手（モーター・ナット）との重なりは body.py の pose_ignore で除いてある。
"""
from .base import *                     # noqa: F401,F403
from .base import math, np
from .hw import MOT, PINS
from .kit import BHEAD, CAP_B, HEAD, K02, K04, K06, NUT, REAR_BOLT, SKIP9
from build123d import Compound, Location, Vector

KEY = {3: 2.5, 4: 3.0, 5: 4.0, 6: 5.0}                                # 六角穴の二面幅
ZINC, BLACK = "#c9ced6", "#1d2126"
STEEL_G = 7.85e-3                                                   # g/mm³
SETS = {}                                                          # 部品名 → [(規格, 本数)]（BOM 用）


def _at(p0, d):
    """p0 を原点、d を +Z とする配置"""
    return Location(Plane(origin=Vector(*p0), z_dir=Vector(*d)))


def bolt(p0, d, dia, L, head="cap", washer=0.0, nut_at=None, nut_h=None):
    """p0 = 座面の中心、d = 頭の向き（座面から外へ）。washer = 座金の厚み。nut_at = 座面からナットの手前の面までの距離"""
    r = dia / 2 - 0.12
    S = []
    z = washer
    if washer:
        S.append(Pos(0, 0, washer / 2) * Cylinder({3: 3.0, 4: 4.5, 5: 5.0, 6: 6.0}[dia], washer))
    if head == "flat":                                              # 皿: 頭の上の面が座面とそろう
        hr, hh = {3: (2.95, 1.7)}[dia]
        S += [Pos(0, 0, -hh / 2) * Cone(dia / 2 - 0.1, hr, hh), Pos(0, 0, -L / 2) * Cylinder(r, L)]
    else:
        hd, hh = (HEAD if head == "cap" else BHEAD)[dia] if head in ("cap", "button") else {5: (8.0, 3.5), 6: (10.0, 4.0)}[dia]
        if head == "hex":
            h = extrude(Polygon(*[(hd / math.sqrt(3) * math.cos(math.radians(60 * i)), hd / math.sqrt(3) * math.sin(math.radians(60 * i))) for i in range(6)], align=None), hh)
            S.append(Pos(0, 0, z) * h)
        else:
            h = Pos(0, 0, z + hh / 2) * Cylinder(hd / 2, hh)
            k = KEY[dia] * (0.8 if head == "button" else 1.0) / math.sqrt(3)
            h -= Pos(0, 0, z + hh * 0.45) * extrude(Polygon(*[(k * math.cos(math.radians(60 * i)), k * math.sin(math.radians(60 * i))) for i in range(6)], align=None), hh)
            S.append(h)
        S.append(Pos(0, 0, z - L / 2 + 0.05) * Cylinder(r, L + 0.1))
    if nut_at is not None:
        af, nh = NUT[dia]
        nh = nh if nut_h is None else nut_h
        n = Pos(0, 0, -nut_at - nh / 2) * Cylinder(af / 2, nh)      # 六角の内接円で代表させる（向きは締めるときに座に合わせる）
        S.append(n)
    s = S[0].fuse(*S[1:]) if len(S) > 1 else S[0]
    return s.moved(_at(p0, d))


def pin(p0, d, dia, L):
    return (Pos(0, 0, -L / 2) * Cylinder(dia / 2 - 0.02, L)).moved(_at(p0, d))


def screw_set(name, qty, spec, desc):
    """ねじのひと組を 1 つの部品として登録する。fn(p) → 立体のリスト。spec = [(規格, 1 組の本数)]"""
    SETS[name] = (qty, spec)

    def deco(fn):
        def shape(p, _f=fn):
            return Compound(children=list(_f(p)))
        g = {}
        project.part(name, kind="purchased", mass_g=None, color=BLACK, qty=qty, desc=desc)(shape)
        project.parts[name].density, project.parts[name].fill = 7.85, 1.0       # 鋼
        return fn
    return deco


def ring(pat_r, angs, z, up, *a, **k):
    """モーター座標で、円周上に並ぶねじ。z = 座面、up = ±1（頭の向き）"""
    return [bolt((*pol(pat_r, t), z), (0, 0, up), *a, **k) for t in angs]


def pins(m, z0, L, up=1):
    return [pin((*pol(m.pin_r, t), z0 + L), (0, 0, 1), 4, L) for t in PINS]


# ------------------------------------------------------------ モーターの固定側（局所 = モーター座標 M の固定側）
@screw_set("scr_hp_fix", 2, [("六角穴付ボタンボルト M4×10", 10)], "股ピッチ: 骨盤 → RS04 の前面")
def _a1(p):
    m = MOT["RS04"]
    return ring(m.f_r, m.f_a, 5.5, 1, 4, 10, "button")


@screw_set("scr_rs04_fix", 4, [("六角穴付ボルト M4×20", 8)], "股ロール・ひざ: 受け板 → RS04 の後ろ面")
def _a2(p):
    m = MOT["RS04"]
    return ring(m.r_r, [a for a in m.r_a if round(a) not in (18, 342)], -m.L - REAR_BOLT["RS04"][1], -1, 4, 20)


@screw_set("scr_rs03_fix", 2, [("六角穴付ボルト M4×20", 4)], "足首ピッチ: すね → RS03 の後ろ面")
def _a3(p):
    m = MOT["RS03"]
    return ring(m.r_r, m.r_a, -m.L - REAR_BOLT["RS03"][1], -1, 4, 20)


@screw_set("scr_yaw_fix", 3, [("六角穴付ボルト M4×14", 8)], "股ヨー・腰ヨー: 軸受リング → RS03 の前面")
def _a4(p):
    m = MOT["RS03"]
    return ring(m.f_r, m.f_a, 7.0, 1, 4, 14)


@screw_set("scr_rs06_fix", 2, [("六角穴付ボルト M3×16", 4)], "肩ロール: 肩ブラケット → RS06 の後ろ面")
def _a5(p):
    m = MOT["RS06"]
    return ring(m.r_r, m.r_a, -m.L - REAR_BOLT["RS06"][1], -1, 3, 16)


@screw_set("scr_rs02_fix", 4, [("六角穴付ボルト M3×25", 6)], "ひじ・足首ロール: 受け板 → RS02 の後ろ面")
def _a6(p):
    m = MOT["RS02"]
    return ring(m.r_r, m.r_a, -m.L - REAR_BOLT["RS02"][1], -1, 3, 25)


@screw_set("scr_sp_fix", 2, [("六角穴付ボルト M3×10", 8)], "肩ピッチ: 肩の台 → RS06 の前面")
def _a7(p):
    m = MOT["RS06"]
    return ring(m.f_r, m.f_a, 3.8, 1, 3, 10)


@screw_set("scr_sy_fix", 2, [("皿ねじ M3×8", 9)], "肩ヨー: 上腕 → RS02 の前面")
def _a8(p):
    m = MOT["RS02"]
    return ring(m.f_r, m.f_a, 3.5, 1, 3, 8, "flat")


@screw_set("scr_wr_fix", 2, [("皿ねじ M3×10", 8)], "手首: 前腕 → RS05 の前面")
def _a9(p):
    m = MOT["RS05"]
    return ring(m.f_r, m.f_a, 3.5, 1, 3, 10, "flat")


# ------------------------------------------------------------ モーターの出力側（局所 = モーター座標 M の出力側）
@screw_set("scr_hp_out", 2, [("六角穴付ボルト M5×20", 9)], "股ピッチ: RS04 の出力 → 股ブラケット")
def _b1(p):
    m = MOT["RS04"]
    return ring(m.fl_r, m.fl_a, m.fz + 14.0, 1, 5, 20)


@screw_set("scr_rs04_out", 4, [("六角穴付ボルト M5×16", 6), ("小形丸座金 M5", 6)], "股ロール・ひざ: RS04 の出力 → U")
def _b2(p):
    m = MOT["RS04"]
    return ring(m.fl_r, [a for a in m.fl_a if round(a) not in SKIP9], m.fz + 10.0, 1, 5, 16, washer=1.0)


@screw_set("scr_yaw_out", 3, [("六角穴付ボルト M4×25", 6), ("平行ピン Φ4×28", 3)], "股ヨー・腰ヨー: RS03 の出力 → カラー → 上のリンク")
def _b3(p):
    m = MOT["RS03"]
    return ring(m.fl_r, m.fl_a, m.fz + 19.5, 1, 4, 25) + pins(m, m.fz - 6.6, 28)


@screw_set("scr_crank", 2, [("六角穴付ボルト M4×14", 6), ("平行ピン Φ4×14", 3)], "足首ピッチ: RS03 の出力 → クランク")
def _b4(p):
    m = MOT["RS03"]
    return ring(m.fl_r, m.fl_a, m.fz + 8.2, 1, 4, 14) + pins(m, m.fz - 6.6, 14)


@screw_set("scr_rs06_out", 2, [("六角穴付ボルト M4×14", 6), ("平座金 M4", 6), ("平行ピン Φ4×12", 3)], "肩ロール: RS06 の出力 → U")
def _b5(p):
    m, k = MOT["RS06"], K06
    return ring(m.fl_r, m.fl_a, k.z_front, 1, 4, 14, washer=0.8) + pins(m, m.fz - 3.9, 12)


@screw_set("scr_rs02_out", 4, [("六角穴付ボルト M4×14", 6), ("平座金 M4", 6), ("平行ピン Φ4×12", 3)], "ひじ・足首ロール: RS02 の出力 → U・足")
def _b6(p):
    m, k = MOT["RS02"], K02
    return ring(m.fl_r, m.fl_a, k.z_front, 1, 4, 14, washer=0.8) + pins(m, m.fz - 5.0, 12)


@screw_set("scr_sp_out", 2, [("六角穴付ボルト M4×14", 6), ("平行ピン Φ4×12", 3)], "肩ピッチ: RS06 の出力 → 肩ブラケット")
def _b7(p):
    m = MOT["RS06"]
    return ring(m.fl_r, m.fl_a, m.fz + 9.5, 1, 4, 14) + pins(m, m.fz - 4.0, 12)


@screw_set("scr_sy_out", 2, [("六角穴付ボルト M4×10", 6), ("平行ピン Φ4×8", 3)], "肩ヨー: RS02 の出力 → 肩の U")
def _b8(p):
    m, k = MOT["RS02"], K06
    return ring(m.fl_r, m.fl_a, m.fz + k.tp - 4.4, 1, 4, 10) + pins(m, m.fz - 5.0, 8)


@screw_set("scr_wr_out", 2, [("六角穴付ボルト M4×14", 6)], "手首: RS05 の出力 → 座 → 手のひら")
def _b9(p):
    m = MOT["RS05"]
    return ring(m.fl_r, m.fl_a, 10.8, 1, 4, 14)


# ------------------------------------------------------------ 軸受ピンのつば（局所 = U の座標）
def _pivot(k, d, L):
    X = k.x0 + k.z_back - k.cap_t
    rs = {"6806": 15.0, "6804": 10.0}[k.brg] + 3.0
    return [bolt((X, *pol(rs + CAP_B[d], a)), (-1, 0, 0), d, L, "button", nut_at=k.cap_t + k.tr - NUT[d][1] - 0.1) for a in (90, 210, 330)]


@screw_set("scr_pv_leg", 4, [("六角穴付ボタンボルト M4×14", 3), ("六角ナット M4", 3)], "脚の軸受ピン")
def _c1(p):
    return _pivot(K04, 4, 14)


@screw_set("scr_pv_sh", 2, [("六角穴付ボタンボルト M3×12", 3), ("六角ナット M3", 3)], "肩の軸受ピン")
def _c2(p):
    return _pivot(K06, 3, 12)


@screw_set("scr_pv_sm", 4, [("六角穴付ボタンボルト M3×12", 3), ("六角ナット M3", 3)], "ひじ・足首の軸受ピン")
def _c3(p):
    return _pivot(K02, 3, 12)


# ------------------------------------------------------------ リンクどうし（局所 = リンク座標）
@screw_set("scr_tie", 1, [("六角ボルト M6×120", 4), ("六角ナット M6", 4), ("平座金 M6", 8)], "骨盤の左右を締める通しボルト")
def _d1(p):
    from .leg import PEL_REC, PEL_TIE, pel_front
    y = pel_front(p) + p.pel_t - PEL_REC
    return [bolt((x, y, z), (0, 1, 0), 6, 120, "hex", washer=1.6, nut_at=2 * y + 1.6) for x, z in PEL_TIE]


@screw_set("scr_waist", 1, [("六角穴付ボルト M5×20", 8), ("六角ナット M5", 8)], "腰のハウジング → 骨盤")
def _d2(p):
    from .leg import PEL_Z, WAIST_BOLTS
    return [bolt((x, y, PEL_Z + 7.0), (0, 0, 1), 5, 20, nut_at=7.0 + 5.6) for x, y in WAIST_BOLTS]


@screw_set("scr_thigh", 2, [("六角穴付ボタンボルト M5×16", 8), ("六角ナット M5", 8)], "太ももの上下の継ぎ目")
def _d3(p):
    z = -p.th_split + p.sp_len / 2
    out = []
    for i in range(8):
        c, s = math.cos(math.radians(45 * i)), math.sin(math.radians(45 * i))
        out.append(bolt((p.tube_a * c, p.tube_a * s, z), (c, s, 0), 5, 16, "button", nut_at=p.tube_a - (p.tube_i - 0.25 - 7.5) + 0.05))
    return out


@screw_set("scr_shank", 2, [("六角穴付ボルト M5×20", 6), ("六角ナット M5", 6)], "ひざの U → すね")
def _d4(p):
    from .leg import Y_PITCH
    k = K04
    return [bolt((x, s * 36, -k.Rin - 5.2), (0, 0, 1), 5, 20, nut_at=k.tp - 5.2 + 9.05) for x in Y_PITCH for s in (-1, 1)]


@screw_set("scr_sjoint", 2, [("六角穴付ボルト M5×60", 2), ("六角穴付ボルト M5×70", 2), ("六角ナット M5", 4)], "すねの上下の継ぎ目（通しボルト）")
def _d5(p):
    from .leg import SH_X, SH_Y
    z = -p.sh_split
    return [bolt((x, SH_Y, z + 10), (0, 1, 0), 5, 60, nut_at=2 * SH_Y) for x in (-13, 13)] + [bolt((SH_X, y, z + 22), (1, 0, 0), 5, 70, nut_at=2 * SH_X) for y in (-10, 10)]


@screw_set("scr_uarm", 2, [("六角穴付ボタンボルト M4×14", 4), ("六角ナット M4", 4)], "上腕の上下の継ぎ目")
def _d6(p):
    z = -p.ua_split + 11.0
    out = []
    for i in range(4):
        c, s = math.cos(math.radians(45 + 90 * i)), math.sin(math.radians(45 + 90 * i))
        out.append(bolt((p.ua_o * c, p.ua_o * s, z), (c, s, 0), 4, 14, "button", nut_at=p.ua_o - (p.ua_i - 0.25 - 6.0) + 0.05))
    return out


@screw_set("scr_farm", 2, [("六角穴付ボルト M4×14", 4), ("六角ナット M4", 4)], "ひじの U → 前腕")
def _d7(p):
    from .arm import FA_PITCH
    k = K02
    return [bolt((x, y, -k.Rin - 4.4), (0, 0, 1), 4, 14, nut_at=k.tp - 4.4 + 5.05) for x, y in FA_PITCH]


@screw_set("scr_frame", 1, [("六角穴付ボルト M5×25", 4), ("六角穴付ボルト M5×16", 4)], "アルミフレームの上下の端")
def _d8(p):
    from .torso import ext_pos, z_base, z_top
    z1, zt = z_base(p)[1], z_top(p)[1]
    return [bolt((x, y, z1 - 12.0), (0, 0, -1), 5, 25) for x, y in ext_pos(p)] + [bolt((x, y, zt - 5.5), (0, 0, 1), 5, 16) for x, y in ext_pos(p)]


@screw_set("scr_mount", 2, [("六角穴付ボルト M5×16", 4), ("T ナット（溝幅 6、M5）", 4)], "肩の台 → アルミフレームの溝")
def _d9(p):
    y = p.ext_y + 20.0
    return [bolt((s * p.ext_x, y, z), (0, 1, 0), 5, 16) for s in (-1, 1) for z in (p.sh_z - 34.0, p.sh_z + 28.0)]


# 置き場所: 固定側 / 出力側のモーターの名前 → ねじの組
ON_FIX = {"hip_pitch": "scr_hp_fix", "hip_roll": "scr_rs04_fix", "hip_yaw": "scr_yaw_fix", "knee": "scr_rs04_fix", "ankle_pitch": "scr_rs03_fix", "ankle_roll": "scr_rs02_fix",
          "waist": "scr_yaw_fix", "sh_pitch": "scr_sp_fix", "sh_roll": "scr_rs06_fix", "sh_yaw": "scr_sy_fix", "elbow": "scr_rs02_fix", "wrist": "scr_wr_fix"}
ON_OUT = {"hip_pitch": "scr_hp_out", "hip_roll": "scr_rs04_out", "hip_yaw": "scr_yaw_out", "knee": "scr_rs04_out", "ankle_pitch": "scr_crank", "ankle_roll": "scr_rs02_out",
          "waist": "scr_yaw_out", "sh_pitch": "scr_sp_out", "sh_roll": "scr_rs06_out", "sh_yaw": "scr_sy_out", "elbow": "scr_rs02_out", "wrist": "scr_wr_out"}
# 部品と同じ場所に置く組: インスタンス名の終わり → 組
ON_PART = {"hip_pivot": "scr_pv_leg", "knee_pivot": "scr_pv_leg", "sh_pivot": "scr_pv_sh", "el_pivot": "scr_pv_sm", "ankle_pivot": "scr_pv_sm", "waist_can": "scr_waist", "thigh_upper": "scr_thigh",
           "knee_yoke": "scr_shank", "shank_lower": "scr_sjoint", "uarm_upper": "scr_uarm", "el_yoke": "scr_farm", "torso_base": "scr_frame", "sm_L": "scr_mount", "sm_R": "scr_mount", "pelvis_L": "scr_tie"}


def add_screws(insts):
    """配置済みの部品に、ねじの組を足す"""
    out = []
    for i in insts:
        side, _, rest = i.name.partition("_")
        key = rest if side in ("L", "R") else i.name
        part = None
        if key.endswith("_m") and key[:-2] in ON_FIX:
            part = ON_FIX[key[:-2]]
        elif key.endswith("_out") and key[:-4] in ON_OUT:
            part = ON_OUT[key[:-4]]
        elif key in ON_PART:
            part = ON_PART[key]
        if part:
            out.append(Inst(f"{i.name}__{part}", part, i.M.copy(), i.group))
    return insts + out
