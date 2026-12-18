"""関節キット：どの関節も同じ考え方で作る。

- モーターは「後ろ面」を受け板（motor_plate）に止める。受け板の裏には軸受の座があり、
  子リンクの U 字（yoke）を、前 = モーターの出力フランジ、後ろ = 軸受のピン（pivot）の両側で支える。
- 高さはすべてモーター座標 M（出力側 +Z、原点 = 固定側の前面）。
"""
import math
from dataclasses import dataclass

from .base import (K8, Rx, Ry, Rz, T, bore, box, build, cyl, frame, fuse, hexa, mv, np, octagon, p, pol, prism, project, roof_pts, up2)
from .hw import BRG, MOT, PINS


G = "はめ合い"
project.param("fit_o", 0.05, "軸受の外輪が入る穴のすき間（半径）。きついときは 0.05 ずつ増やす", group=G)
project.param("fit_i", 0.03, "軸受の内輪に入る軸のすき間（半径）", group=G)
project.param("fit_pin", 0.05, "モーターのピン（Φ4・Φ6）の穴のすき間（半径）", group=G)
P = project.p


@dataclass(frozen=True)
class Kit:
    mot: str
    brg: str
    x0: float           # 関節の中心から、モーター前面までの距離（軸方向。+ = 出力側）
    g1: float           # 駆動基板ケースの後ろのすき間（RS04 はケーブルを軸の中心へ回す空間）
    tb: float           # 受け板の底の厚み（軸受の座 + 抜け止めの縁）
    g2: float           # 受け板と U の後ろ腕のすき間
    tr: float           # 後ろ腕の厚み
    zfi: float          # 前腕の内面の高さ
    tf: float           # 前腕の厚み
    Rd: float           # 受け板の半径
    Rin: float          # U の底板の内面までの距離（軸から）
    tp: float           # 底板の厚み
    W: float            # U の幅
    cap_t: float = 4.0

    @property
    def m(self):
        return MOT[self.mot]

    @property
    def z_house(self):  # 駆動基板ケースの後端
        return -self.m.L - self.m.Lb

    @property
    def z_pock(self):   # 受け板のくぼみの底
        return self.z_house - self.g1

    @property
    def z_plate(self):  # 受け板の後ろの面
        return self.z_pock - self.tb

    @property
    def z_arm(self):    # 後ろ腕の内面
        return self.z_plate - self.g2

    @property
    def z_back(self):   # 後ろ腕の外面
        return self.z_arm - self.tr

    @property
    def z_front(self):  # 前腕の外面
        return self.zfi + self.tf

    @property
    def Rout(self):
        return self.Rin + self.tp


# 脚（RS04: 股ロール・ひざ）、肩（RS06: 肩ロール）、ひじ・足首ロール（RS02）
K04 = Kit("RS04", "6806", 44.4, 8.5, 9.0, 4.0, 10.0, 2.5, 13.0, 62.0, 63.0, 12.0, 92.0)
K06 = Kit("RS06", "6804", 36.3, 0.8, 9.0, 1.2, 8.0, 2.5, 7.7, 46.0, 47.0, 9.0, 72.0, 3.0)
K02 = Kit("RS02", "6804", 26.0, 0.8, 9.0, 1.2, 8.0, 4.0, 8.7, 41.0, 42.0, 8.5, 64.0, 3.0)

REAR_BOLT = {"RS04": (4, 14.5), "RS03": (4, 9.0), "RS06": (3, 8.0), "RS02": (3, 15.0)}     # 後ろ面の取付ねじ（M, ねじ頭の下の厚み）
CLR = {3: 3.4, 4: 4.5, 5: 5.5, 6: 6.6, 8: 8.6}
HEAD = {3: (5.5, 3.0), 4: (7.0, 4.0), 5: (8.5, 5.0), 6: (10.0, 6.0)}                   # 六角穴付ボルトの頭（径, 高さ）
BHEAD = {3: (5.7, 1.65), 4: (7.6, 2.2), 5: (9.5, 2.75)}                                # 六角穴付ボタンボルトの頭
NUT = {3: (5.5, 2.4), 4: (7.0, 3.2), 5: (8.0, 4.0), 6: (10.0, 5.0)}                    # 六角ナット（二面幅, 高さ）


CAP_B = {3: 5.2, 4: 5.8}                                           # 軸受ピンのつばのねじの位置（ピンの差し込み半径から外へ。ねじの太さごと）
SKIP9 = (30, 150, 270)                                              # RS04 の U は 9 本のうち 6 本＋ピン 3 本で締める（隣どうしの座ぐりの間が薄くなるため、まん中を使わない）
HEADS = {"RS03": (4.1, 4.6, (22.5, 157.5, 202.5, 337.5)), "RS06": (3.3, 3.6, (22.5, 157.5, 202.5, 337.5)), "RS02": (3.4, 3.0, (20, 340, 180))}


def head_relief(mot, up=None, rho=0.0):
    """モーターを組んであるねじの頭（後ろ面から 2.4〜4mm 出ている）の逃げ"""
    m = MOT[mot]
    if mot not in HEADS:
        return []
    r, h, angs = HEADS[mot]
    out = [bore(r, "z", -m.L - h, -m.L + 1, pol(m.f_r, a + rho), up) for a in angs]
    if mot == "RS02":                                              # ケースのくぼみとの間に残る薄い壁をなくす
        out += [mv(box(m.Rb - 4.5, m.f_r + 0.4, -w, w, -m.L - h, -m.L + 1), Rz(a + rho)) for a, w in ((0.0, 15.9), (180.0, r * 0.98))]
    return out


def nut(af, axis, a0, a1, c, up=None):
    """六角ナットの座。横向きに印刷されるときは、平らな面を上にする（天井が短いブリッジで済む）"""
    v = up2(axis, up)
    return hexa(af, axis, a0, a1, c, rot=0.0 if v is None or abs(v[0]) > 0.5 else 30.0)


def rear_holes(k, z_out, up=None, skip=(), rho=0.0, through=0.0):
    """後ろ面の取付ねじの穴（M 座標。z_out = 受け板の外面）。rho = モーターを軸まわりに回す角度"""
    m = MOT[k.mot] if isinstance(k, Kit) else MOT[k]
    key = m.key
    d, grip = REAR_BOLT[key]
    hd = HEAD[d][0] + {"RS04": 0.8, "RS02": 0.8}.get(key, 1.0)
    cuts = []
    for a in m.r_a:
        if round(a) in skip:
            continue
        c = pol(m.r_r, a + rho)
        cuts.append(cyl(CLR[d] / 2, "z", z_out - 1, -m.L + 1, c))
        cuts.append(bore(hd / 2, "z", z_out - 1 - through, -m.L - grip, c, up))
    return cuts


def bearing_seat(brg, z_out, sign, up=None, clr=None, lip=2.2):
    """軸受の座（外輪のはめ込み）。z_out = 座の口の高さ、sign = 奥へ向かう向き（±1）。奥に抜け止めの縁を残す"""
    d, D, w, _ = BRG[brg]
    clr = P.fit_o if clr is None else clr
    depth = w + 0.2
    return [bore(D / 2 + clr, "z", z_out - sign * 1.0, z_out + sign * depth, (0, 0), up),
            bore(D / 2 - lip, "z", z_out, z_out + sign * (depth + 30), (0, 0), up)]


def plate_cuts(k: Kit, up=None, rho=0.0, notches=(0.0, 180.0), notch_w=None, skip=(), through=0.0, pocket8=False):
    """受け板（motor_plate）から引く形: ケースのくぼみ・取付ねじ・軸受の座・コネクタの切り欠き"""
    m = k.m
    cuts = []
    r = m.Rb + {"RS04": 0.9, "RS06": 1.2, "RS02": 0.7}[k.mot]
    z1 = k.z_house - 0.8
    # RS04 のケーブル側（−x）はケースが平ら（中心から 42mm）なので、印刷で上になるときは天井を少し下げ、ねじ穴との間の肉を残す
    low = dict(beta=49.0, h=46.2) if (k.mot == "RS04" and up == "-x") else {}
    cuts.append(bore(r, "z", z1, -m.L + 1, (0, 0), up, **low))
    if k.g1 > 2:
        cuts.append(bore(38.0, "z", k.z_pock, z1 + 1, (0, 0), up))              # 付属ケーブルを軸の中心へ回す空間
    d, D, w, _ = BRG[k.brg]
    cuts.append(bore(D / 2 + P.fit_o, "z", k.z_plate - 1, k.z_plate + w + 0.2, (0, 0), up))
    cuts.append(bore(D / 2 - 2.2, "z", k.z_plate, k.z_pock + 1, (0, 0), up))
    cuts += rear_holes(k, k.z_plate, up, skip, rho, through)
    cuts += head_relief(k.mot, up, rho)
    if k.mot == "RS02":                                            # ケースから少し出ているコネクタの逃げ（2 か所。印刷で上になる側は屋根の幅に合わせる）
        cuts += [mv(box(m.conn_r - 12, m.conn_r + 1.0, -w_, w_, z1, -m.L + 1), Rz(a))
                 for a in m.conn for w_ in ((K8 * r + 0.1) if up == ("+x" if a == 0 else "-x") else 8.25,)]
    nw = (m.conn_w + 2.0) if notch_w is None else notch_w
    for a in notches:
        cuts.append(mv(box(m.conn_r - 18, k.Rd + 2, -nw, nw, k.z_pock, -m.L + 1), Rz(a)))
    return cuts


def flange_cuts(mot, z_face, z_out, up=None, under=None, rho=0.0, center=True, pin_dep=None, head=None, through=0.0, deeper=0.0, skip=()):
    """出力フランジに合う穴。z_face = フランジに当たる面、z_out = ボルトの頭がある外側の面（z_out > z_face）。
    under = ねじ頭の下の厚み（フランジの面から）"""
    m = MOT[mot]
    d = int(m.fl_d)
    hd = (HEAD[d][0] + 1.0) if head is None else head
    cuts = []
    for a in m.fl_a:
        if round(a) in skip:
            continue
        c = pol(m.fl_r, a + rho)
        cuts.append(cyl(CLR[d] / 2, "z", z_face - 1 - deeper, z_out + 1, c))
        if under is not None and z_out - z_face - under > 0.2:
            cuts.append(bore(hd / 2, "z", z_face + under, z_out + 1 + through, c, up))
    if mot == "RS04" and under is not None and not skip:                        # 30° おきに並ぶ座ぐりは、間の薄い壁を残さずつなげる
        for a in (15, 45, 135, 165, 255, 285):
            c = pol(m.fl_r * math.cos(math.radians(15)), a + rho)
            cuts.append(mv(box(-2.0, 2.0, -1.5, 1.5, z_face + under, z_out + 1), T(c[0], c[1], 0) @ Rz(a + rho)))
    for a in PINS:
        c = pol(m.pin_r, a + rho)
        dep = (m.pin_out + 0.5 if m.pin_out > 0 else min(8.0, (under or 8.5) - 0.8)) if pin_dep is None else pin_dep
        cuts.append(bore(m.pin_d / 2 + P.fit_pin, "z", z_face - 1, z_face + dep, c, up))
    if center:
        rc = {"RS04": 11.0, "RS03": 9.0, "RS06": 6.5, "RS02": 6.0, "RS05": 4.0}[mot]
        cuts.append(bore(rc, "z", z_face - 1, z_out + 1, (0, 0), up))
    return cuts


# ------------------------------------------------------------ U 字リンク（yoke）。局所座標 Y: X = モーター軸（出力側 +）、Z = 上、Y = 幅
TO_Y = frame((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))        # M → yoke: z_M → X、x_M → Y、y_M → Z


def yoke_outline(k, z1, z2, w2):
    W = k.W / 2
    return [(-W, -k.Rout), (W, -k.Rout), (W, z1), (w2, z2), (-w2, z2), (-W, z1)]


def yoke(k: Kit, base_cuts=(), under=None, ztop=None, w2=None, adds=(), slim=True):
    """一体型の U。幅方向（Y）を縦にして印刷する → 層が U に沿って続くので、腕の付け根がはがれにくい"""
    X = k.x0
    zt = (k.m.fr + 8.0) if ztop is None else ztop
    W = k.W / 2
    w2 = W - 28.0 if w2 is None else w2
    z1 = zt - (W - w2)                                       # 45° で落とす
    pts = yoke_outline(k, z1, zt, w2)
    xa, xb = X + k.z_back, X + k.z_front
    A = [prism(pts, "x", X + k.zfi, xb), prism(pts, "x", xa, X + k.z_arm), box(xa, xb, -W, W, -k.Rout, -k.Rin)]
    # 腕と底板の内側の角を 45° で補強
    c = 6.0
    for x, s in ((X + k.zfi, -1), (X + k.z_arm, 1)):
        A.append(prism([(x + s * -0.1, -k.Rin - 0.1), (x + s * c, -k.Rin - 0.1), (x + s * -0.1, -k.Rin + c)], "y", -W, W)
                 if k.Rin - k.Rd > c else None)
    A = [a for a in A if a is not None]
    if k.zfi > k.m.fz + 0.01:
        A.append(cyl(k.m.fr - 0.5, "x", X + k.m.fz, X + k.zfi + 0.5))              # フランジに当たる台座
    # 出力フランジのボルト。RS04 は M5 を座ぐりに沈め、小さい機種は M4 を外側の面で締める（座ぐりがないので、ピンを外から通せる）。どちらも座金を入れる
    fl = (flange_cuts(k.mot, k.m.fz, k.z_front, "+x", under, skip=SKIP9, head=11.0) if k.mot == "RS04" else
          flange_cuts(k.mot, k.m.fz, k.z_front, "+x", None, pin_dep=k.z_front - k.m.fz + 1.0))
    cuts = [mv(s, T(X, 0, 0) @ TO_Y) for s in fl]                   # M の +x = 幅方向
    d, D, w, _ = BRG[k.brg]
    rs = d / 2 + 3.0
    cuts.append(bore(rs + 0.1, "x", xa - 1, X + k.z_arm + 1, (0, 0), "+y"))
    nd = 3 if k.cap_t < 4 else 4
    for a in (90, 210, 330):
        cy, cz = pol(rs + CAP_B[nd], a)
        cuts.append(cyl(CLR[nd] / 2, "x", xa - 1, X + k.z_arm + 1, (cy, cz)))
        cuts.append(hexa(NUT[nd][0] + 0.3, "x", X + k.z_arm - NUT[nd][1] - 0.2, X + k.z_arm + 1, (cy, cz)))
    cuts += list(base_cuts)
    return build(A + list(adds), cuts)


def pivot(k: Kit):
    """軸受のピン（後ろ腕の外からはめてねじ 3 本）。局所: X = モーター軸、つば裏 = 後ろ腕の外面"""
    X = k.x0
    d, D, w, _ = BRG[k.brg]
    rs = d / 2 + 3.0
    xa = X + k.z_back
    nd = 3 if k.cap_t < 4 else 4
    s = fuse(cyl(rs + CAP_B[nd] + 3.8, "x", xa - k.cap_t, xa), cyl(rs, "x", xa - 0.5, X + k.z_arm + k.g2 - 0.4), cyl(d / 2 - P.fit_i, "x", xa, X + k.z_plate + w - 0.3))
    cuts = [cyl(d / 2 - 4.5, "x", xa - k.cap_t - 1, X + k.z_plate + w + 1)]
    for a in (90, 210, 330):
        cuts.append(cyl(CLR[nd] / 2, "x", xa - k.cap_t - 1, xa + 1, pol(rs + CAP_B[nd], a)))
    return s.cut(*cuts).clean()


def oct_tube(ao, ai, z0, z1):
    return prism(octagon(ao), "z", z0, z1) - prism(octagon(ai), "z", z0 - 1, z1 + 1)


def place_motor(M):
    """モーター座標 → 世界（rho は呼ぶ側で掛ける）"""
    return M
