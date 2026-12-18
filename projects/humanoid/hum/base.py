"""プロジェクト本体と、形を作る小道具。"""
import math

import numpy as np
from build123d import Align, Axis, Box, Circle, Cone, Cylinder, Line, Plane, Polygon, Pos, Rot, Sphere, ThreePointArc, chamfer, extrude, fillet, loft, make_face

from kenzu import Project
from kenzu.assembly import Inst, Rx, Ry, Rz, T, apply, frame, to_location

project = Project("humanoid", title="1.6m ヒューマノイド（RobStride ×23 + STS3215 ×4）",
                  desc="市販の一体型モーター・電池・電源基板の実寸に合わせて設計した、3D プリント＋アルミフレーム構造の二足歩行ロボット")
p = project.p
project.bed = (256, 256, 256)
project.printer.update(max_overhang_deg=50.0, ok_overhang_mm=2.5, max_bridge_mm=40.0)

S_Y = np.diag([1.0, -1.0, 1.0, 1.0])          # 左右反転


# ------------------------------------------------------------ 形の小道具
def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(abs(x1 - x0), abs(y1 - y0), abs(z1 - z0))


def mv(shape, M):
    """4x4 行列で置き直す（回転と平行移動だけ）"""
    loc, mir = to_location(M)
    assert not mir, "鏡像は mirrored() を使う"
    return shape.moved(loc)


def fuse(*s):
    s = [q for q in s if q is not None]
    return s[0].fuse(*s[1:]).clean() if len(s) > 1 else s[0]


def build(adds, cuts):
    """足す形をまとめて結合してから、引く形をまとめて引く（OCC のブーリアンを安定させるため）"""
    s = fuse(*adds)
    return s.cut(*cuts).clean() if cuts else s


def prism(pts, axis, a0, a1):
    """多角形の柱。axis に垂直な面の座標: x→(y, z)、y→(x, z)、z→(x, y)"""
    return _ext(Polygon(*[tuple(map(float, q)) for q in pts], align=None), axis, a0, a1)


def _ext(sketch, axis, a0, a1):
    """軸に垂直な面に描いた輪郭を、a0 から a1 まで押し出す"""
    a0, a1 = min(a0, a1), max(a0, a1)
    plane, d = {"x": (Plane.YZ, (1, 0, 0)), "y": (Plane.XZ, (0, 1, 0)), "z": (Plane.XY, (0, 0, 1))}[axis]
    s = extrude(plane * sketch, a1 - a0, dir=d)
    bb = s.bounding_box()
    if axis == "x":
        return Pos(a0 - bb.min.X, 0, 0) * s
    if axis == "y":
        return Pos(0, a0 - bb.min.Y, 0) * s
    return Pos(0, 0, a0 - bb.min.Z) * s


def cyl(r, axis, a0, a1, c=(0.0, 0.0)):
    a0, a1 = min(a0, a1), max(a0, a1)
    m, h = (a0 + a1) / 2, a1 - a0
    if axis == "x":
        return Pos(m, c[0], c[1]) * Rot(0, 90, 0) * Cylinder(r, h)
    if axis == "y":
        return Pos(c[0], m, c[1]) * Rot(90, 0, 0) * Cylinder(r, h)
    return Pos(c[0], c[1], m) * Cylinder(r, h)


AX2 = {"x": ("y", "z"), "y": ("x", "z"), "z": ("x", "y")}
K8 = math.sqrt(2) - 1


def up2(axis, up):
    """印刷の上向き up（'+x' など）を、axis に垂直な面の 2 次元ベクトルにする。軸と平行なら None"""
    if up is None or up[1] == axis:
        return None
    a, b = AX2[axis]
    s = 1.0 if up[0] == "+" else -1.0
    return (s, 0.0) if up[1] == a else (0.0, s)


def roof_pts(r, v, beta=45.0, h=None):
    """円の上側（印刷の上向き v）を、鉛直から beta° の屋根＋短い平らな天井（高さ h、既定は r）にした輪郭。サポートなしで横穴を刷るため。
    戻り値: 円弧の始点・いちばん下・終点、天井の 2 点"""
    u = (v[1], -v[0])
    al = math.radians(90.0 - beta)
    h = r * 1.0005 if h is None else h
    xh = (r - h * math.cos(al)) / math.sin(al)
    P = [(-r * math.sin(al), r * math.cos(al)), (0.0, -r), (r * math.sin(al), r * math.cos(al)), (xh, h), (-xh, h)]
    return [(a * u[0] + b * v[0], a * u[1] + b * v[1]) for a, b in P]


def bore(r, axis, a0, a1, c=(0.0, 0.0), up=None, thr=2.6, beta=45.0, h=None):
    """穴（引く形）。横向きに印刷される大きめの穴は、上側を屋根形にする（下の 3/4 は本物の円弧。STEP を切削に出しても穴の径が読める）"""
    v = up2(axis, up)
    if v is None or r < thr:
        return cyl(r, axis, a0, a1, c)
    P = [(a + c[0], b + c[1]) for a, b in roof_pts(r, v, beta=beta, h=h)]
    return _ext(make_face([ThreePointArc(P[0], P[1], P[2]), Line(P[2], P[3]), Line(P[3], P[4]), Line(P[4], P[0])]), axis, a0, a1)


def hexa(af, axis, a0, a1, c=(0.0, 0.0), rot=0.0):
    """二面幅 af の六角柱（ナットの座）。rot=0 で平らな面が第 1 座標の ± 側"""
    r = af / math.sqrt(3)
    pts = [(c[0] + r * math.cos(math.radians(30 + 60 * i + rot)), c[1] + r * math.sin(math.radians(30 + 60 * i + rot))) for i in range(6)]
    return prism(pts, axis, a0, a1)


def octagon(a, rot=22.5):
    """内接円の半径（面までの距離）a の八角形。rot=22.5 で面が 0°, 45°, 90°… を向く"""
    r = a / math.cos(math.radians(22.5))
    return [(r * math.cos(math.radians(rot + 45 * i)), r * math.sin(math.radians(rot + 45 * i))) for i in range(8)]


def pol(r, deg, c=(0.0, 0.0)):
    return (c[0] + r * math.cos(math.radians(deg)), c[1] + r * math.sin(math.radians(deg)))


def rect_c(x, y, c):
    """角を 45° で c だけ落とした長方形（中心 0、半幅 x, y）"""
    return [(x, -y + c), (x, y - c), (x - c, y), (-x + c, y), (-x, y - c), (-x, -y + c), (-x + c, -y), (x - c, -y)]


def rect_c2(x0, x1, y0, y1, c):
    return [(x1, y0 + c), (x1, y1 - c), (x1 - c, y1), (x0 + c, y1), (x0, y1 - c), (x0, y0 + c), (x0 + c, y0), (x1 - c, y0)]


def frustum(pts0, z0, pts1, z1):
    """上下で形の違う多角形（頂点の数は同じ）をつないだ立体"""
    a = Pos(0, 0, z0) * Polygon(*[tuple(map(float, q)) for q in pts0], align=None)
    b = Pos(0, 0, z1) * Polygon(*[tuple(map(float, q)) for q in pts1], align=None)
    return loft([a, b], ruled=True)


def inset(pts, d):
    """凸多角形（反時計回り）の各辺を内側へ d だけ平行移動した多角形。d は数か、辺ごとのリスト（辺 i = 頂点 i→i+1）"""
    n = len(pts)
    ds = [float(d)] * n if not hasattr(d, "__len__") else list(d)
    L = []
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        ux, uy = x1 - x0, y1 - y0
        h = math.hypot(ux, uy)
        nx, ny = -uy / h, ux / h                                   # 内向きの法線
        L.append((nx, ny, nx * x0 + ny * y0 + ds[i]))
    out = []
    for i in range(n):
        a, b = L[i - 1], L[i]
        det = a[0] * b[1] - a[1] * b[0]
        out.append(((a[2] * b[1] - a[1] * b[2]) / det, (a[0] * b[2] - a[2] * b[0]) / det))
    return out


def stack(secs):
    """[(z, 多角形), ...] を下から順につないだ立体"""
    return fuse(*[frustum(secs[i][1], secs[i][0], secs[i + 1][1], secs[i + 1][0]) for i in range(len(secs) - 1)])
