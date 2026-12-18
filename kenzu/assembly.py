"""多部品の組立：姿勢（関節角度）ごとの配置、干渉検査、質量と重心。

- 配置は 4x4 の同次変換行列（部品のローカル座標 → 全体座標）で持つ。
  行列式が負なら鏡像（左右反転した部品）として扱う。
- 干渉検査は Manifold（メッシュのブーリアン演算）で行うので、数十部品 × 多数の姿勢でも速い。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import manifold3d as m3d
import trimesh
from build123d import Location, Plane, Vector

# ------------------------------------------------------------
# 変換行列のヘルパー（角度は度）
# ------------------------------------------------------------
I4 = np.eye(4)
FLIP_X = np.diag([-1.0, 1, 1, 1])
FLIP_Y = np.diag([1.0, -1, 1, 1])
FLIP_Z = np.diag([1.0, 1, -1, 1])


def T(x=0.0, y=0.0, z=0.0):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    if axis == "x":
        m[1:3, 1:3] = [[c, -s], [s, c]]
    elif axis == "y":
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    else:
        m[0:2, 0:2] = [[c, -s], [s, c]]
    return m


def Rx(deg):
    return _rot("x", deg)


def Ry(deg):
    return _rot("y", deg)


def Rz(deg):
    return _rot("z", deg)


def frame(origin, X, Y, Z):
    """ローカル軸 X, Y, Z（全体座標での向き）と原点から変換行列を作る。"""
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = X, Y, Z
    m[:3, 3] = origin
    return m


def apply(M, pts):
    pts = np.asarray(pts, dtype=float)
    return pts @ M[:3, :3].T + M[:3, 3]


def to_location(M):
    """行列 → (build123d の Location, 鏡像フラグ)。鏡像はローカル Y を反転してから配置する。"""
    mirrored = np.linalg.det(M[:3, :3]) < 0
    if mirrored:
        M = M @ FLIP_Y
    o, X, Z = M[:3, 3], M[:3, 0], M[:3, 2]
    return Location(Plane(origin=Vector(*o), x_dir=Vector(*X), z_dir=Vector(*Z))), mirrored


@dataclass
class Inst:
    """組立の中の部品 1 個（同じ部品を何度も使える）。"""
    name: str
    part: str
    M: np.ndarray = field(default_factory=lambda: np.eye(4))
    group: str = ""


# ------------------------------------------------------------
# 干渉検査
# ------------------------------------------------------------
def _to_manifold(mesh: trimesh.Trimesh):
    mm = m3d.Mesh(vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                  tri_verts=np.asarray(mesh.faces, dtype=np.uint32))
    man = m3d.Manifold(mm)
    if man.status() != m3d.Error.NoError or man.is_empty():
        # 水密でないメッシュは凸包で代用（保守的に大きめ）
        man = m3d.Manifold.hull_points(np.asarray(mesh.vertices, dtype=np.float32))
    return man


class CollisionWorld:
    def __init__(self, meshes: dict):
        self.man = {k: _to_manifold(m) for k, m in meshes.items()}
        self.box = {}
        for k, m in meshes.items():
            lo, hi = m.bounds
            self.box[k] = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    def placed(self, inst: Inst):
        M = inst.M
        return self.man[inst.part].transform(np.asarray(M[:3, :], dtype=np.float32))

    def aabb(self, inst: Inst):
        p = apply(inst.M, self.box[inst.part])
        return p.min(0), p.max(0)

    def check(self, insts, ignore=(), tol_mm3=1.0, clearance=0.0, cache=None, keys=None):
        """全ペアの重なり体積。ignore は (部品名 or インスタンス名 or グループ名) のペアの集合。
        cache（kenzu.cache.Cache）と keys（部品名 → 形のキー）を渡すと、同じ部品の組・同じ相対位置の結果を使い回す。"""
        ignore = {frozenset(x) for x in ignore}
        boxes = [self.aabb(i) for i in insts]
        placed = {}
        hits, near = [], []
        for a in range(len(insts)):
            for b in range(a + 1, len(insts)):
                ia, ib = insts[a], insts[b]
                ks = [frozenset((ia.name, ib.name)), frozenset((ia.part, ib.part))]
                if ia.group and ib.group:
                    ks.append(frozenset((ia.group, ib.group)))
                if any(k in ignore for k in ks):
                    continue
                (la, ha), (lb, hb) = boxes[a], boxes[b]
                if np.any(la > hb + clearance) or np.any(lb > ha + clearance):
                    continue
                pk = None
                if cache is not None and keys and clearance <= 0 and ia.part in keys and ib.part in keys:
                    pk = cache.pair_key(keys[ia.part], keys[ib.part], ia.M, ib.M, tol_mm3)
                    if pk in cache.pairs:
                        cache.hits["pair"] += 1
                        v = cache.pairs[pk]
                        if v > tol_mm3:
                            hits.append({"a": ia.name, "b": ib.name, "overlap_mm3": round(float(v), 2)})
                        continue
                if a not in placed:
                    placed[a] = self.placed(ia)
                if b not in placed:
                    placed[b] = self.placed(ib)
                ma, mb = placed[a], placed[b]
                v = (ma ^ mb).volume()
                if pk is not None:
                    cache.hits["pair_miss"] += 1
                    cache.pairs[pk] = float(v)
                if v > tol_mm3:
                    hits.append({"a": ia.name, "b": ib.name, "overlap_mm3": round(float(v), 2)})
                elif clearance > 0:
                    g = ma.min_gap(mb, clearance)
                    if g < clearance:
                        near.append({"a": ia.name, "b": ib.name, "gap_mm": round(float(g), 2)})
        return hits, near


# ------------------------------------------------------------
# 質量と重心
# ------------------------------------------------------------
def mass_properties(insts, part_mass: dict, part_centroid: dict):
    """part_mass[g], part_centroid[ローカル座標] から、全体の質量と重心を求める。"""
    total, mom = 0.0, np.zeros(3)
    rows = {}
    for i in insts:
        m = part_mass.get(i.part, 0.0)
        if m <= 0:
            continue
        c = apply(i.M, [part_centroid[i.part]])[0]
        total += m
        mom += m * c
        r = rows.setdefault(i.part, [0, 0.0])
        r[0] += 1
        r[1] += m
    com = mom / total if total > 0 else np.zeros(3)
    return total, com, rows
