"""購入品の公式の外形データ（メーカーの STEP など）との照合。

kenzu の購入品は、穴やコネクタだけを正確に描いた簡略な形にすることが多い。そこで、メーカーの外形データを
部品に結び付けておき、ビルドのたびに次の 2 つを調べる。
  1. はみ出し: 公式の外形が kenzu の形からどれだけはみ出すか（簡略化で見落とした出っ張りが分かる）
  2. 食い込み: 組立の中で、公式の外形の表面が印刷部品の中に入っていないか（実物で当たるか）

    from kenzu import Ref
    @project.part(kind="purchased", ref=Ref("$VENDOR/RS04.step", M=T(0, 0, -25) @ Rz(105)))
    def rs04(p): ...

- path は project.py のフォルダからの相対パスか絶対パス。$名前 は環境変数に置き換える（配布できないデータの置き場所）
- ファイルが無ければ照合を省き、レポートにそう書く（不合格にはしない）
- M は「公式データの座標 → 部品の座標」の 4×4 行列。keep は部品の座標での三角形の中心 (N,3) → 残すか (N,) を返す関数
  （モーターの回る側と回らない側を別の部品にしているときに使う）
- project.ref_ignore = [(部品名かインスタンス名, 相手), ...] で、分かっている食い込み（曲がるケーブルなど）を除く
- 食い込みを調べる相手は印刷部品。購入品も相手にするときは project.ref_against = ("brg", "frame") のように部品名の頭を並べる
"""
from __future__ import annotations

import inspect
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .assembly import apply
from .cache import Cache, file_hash, h


@dataclass
class Ref:
    path: str
    M: np.ndarray | None = None
    keep: Callable | None = None
    tol: float = 0.15                   # mm。これより浅い食い込みは数えない（メッシュの誤差）
    note: str = ""
    points: int = 30000                 # 表面から取る点の数

    def key(self):
        src = ""
        if self.keep is not None:
            try:
                src = inspect.getsource(self.keep)
            except (OSError, TypeError):
                src = repr(self.keep)
        return h(self.path, None if self.M is None else np.round(np.asarray(self.M, float), 6), src, self.tol, self.points)


def resolve(prj, ref: Ref):
    p = os.path.expandvars(ref.path)
    if "$" in p:
        return None
    p = Path(p)
    if not p.is_absolute() and prj.root is not None:
        p = prj.root / p
    return p if p.is_file() else None


def load(prj, ref: Ref, cache: Cache | None = None):
    """公式データ → 部品の座標の三角形メッシュ（無ければ None）"""
    import trimesh
    path = resolve(prj, ref)
    if path is None:
        return None
    ck = h("ref", ref.key(), file_hash(path))
    ent = cache.get_obj(ck) if cache is not None else None
    if ent is not None:
        return trimesh.Trimesh(ent[0], ent[1], process=False)
    if path.suffix.lower() in (".step", ".stp"):
        from build123d import import_step
        from .geom import to_mesh
        m = to_mesh(import_step(str(path)), tol=0.05, ang=0.2)
    else:
        m = trimesh.load(str(path), force="mesh")
    if ref.M is not None:
        m.apply_transform(np.asarray(ref.M, float))
    if ref.keep is not None:
        k = np.asarray(ref.keep(m.triangles_center), bool)
        m = m.submesh([np.flatnonzero(k)], append=True)
    if cache is not None:
        cache.put_obj(ck, (np.asarray(m.vertices), np.asarray(m.faces)))
    return m


def _ignored(ignore, a, b):
    names_a, names_b = set(a), set(b)
    for x, y in ignore:
        if (x in names_a and y in names_b) or (x in names_b and y in names_a):
            return True
    return False


def check(prj, poses=None, cache=None, log=None, shapes=None, keys=None):
    """公式データのある部品を照合する。poses は姿勢名のリスト（省くと最初の姿勢）。
    戻り値: {"parts": {部品: {...}}, "poses": {姿勢: [食い込み...]}, "problems": [...], "skipped": [...]}"""
    from .build import _coll_mesh, make_shapes
    import trimesh
    refs = {n: d for n, d in prj.parts.items() if d.ref is not None}
    res = {"parts": {}, "poses": {}, "problems": [], "skipped": []}
    if not refs:
        return res
    own = cache is None
    if shapes is None:
        shapes, keys, cache = make_shapes(prj, cache)
    pts = {}
    for n, d in refs.items():
        m = load(prj, d.ref, cache)
        if m is None or len(m.faces) == 0:
            res["skipped"].append(f"{n}: {d.ref.path} が無いので照合を省略")
            continue
        P = trimesh.sample.sample_surface_even(m, d.ref.points, seed=1)[0]
        pts[n] = P
        cm = _coll_mesh(cache, keys[n], shapes[n])
        out_ = ~cm.contains(P)
        dist = np.zeros(len(P))
        if out_.any():
            dist[out_] = np.abs(trimesh.proximity.closest_point(cm, P[out_])[1])
        far = dist > 0.5
        r = {"file": str(d.ref.path), "points": int(len(P)), "outside_max_mm": round(float(dist.max()), 2),
             "outside_share": round(float(far.mean()), 4)}
        if far.any():
            r["outside_at_mm"] = np.round(P[np.argmax(dist)], 1).tolist()
        res["parts"][n] = r
        if log:
            log(f"  照合 {n}: 公式の外形は kenzu の形から最大 {r['outside_max_mm']} mm はみ出す（0.5 mm を超える点 {r['outside_share'] * 100:.1f}%）")
    if not pts or prj.layout_fn is None or not prj.poses:
        if own:
            cache.save()
        return res
    against = tuple(getattr(prj, "ref_against", ()))
    ignore = list(getattr(prj, "ref_ignore", ()))
    for pn in (poses or [next(iter(prj.poses))]):
        insts = [i for i in prj.layout_fn(prj.p, prj.poses[pn]) if i.part in shapes]
        others = [i for i in insts if prj.parts[i.part].kind == "printed" or (against and i.part.startswith(against))]
        meshes = {}
        found = []
        for i in insts:
            if i.part not in pts:
                continue
            X = apply(i.M, pts[i.part])
            lo, hi = X.min(0) - 1, X.max(0) + 1
            for q in others:
                if q.name == i.name or _ignored(ignore, (i.name, i.part, i.group), (q.name, q.part, q.group)):
                    continue
                if q.part not in meshes:
                    meshes[q.part] = _coll_mesh(cache, keys[q.part], shapes[q.part])
                m = meshes[q.part]
                bb = apply(q.M, np.array([[x, y, z] for x in m.bounds[:, 0] for y in m.bounds[:, 1] for z in m.bounds[:, 2]]))
                if np.any(bb.min(0) > hi) or np.any(bb.max(0) < lo):
                    continue
                Y = apply(np.linalg.inv(q.M), X)
                s = np.all((Y > m.bounds[0]) & (Y < m.bounds[1]), axis=1)
                if s.sum() < 3:
                    continue
                Z = Y[s]
                ins = m.contains(Z)
                if ins.sum() < 3:
                    continue
                dz = np.abs(trimesh.proximity.closest_point(m, Z[ins])[1])
                deep = dz > prj.parts[i.part].ref.tol
                if deep.sum() < 3:
                    continue
                w = np.flatnonzero(s)[np.flatnonzero(ins)[deep]]
                found.append({"a": i.name, "b": q.name, "depth_mm": round(float(dz.max()), 2), "points": int(deep.sum()),
                              "at_mm": np.round(pts[i.part][w].mean(0), 1).tolist()})
        res["poses"][pn] = found
        for f in found:
            res["problems"].append(f"公式の外形 {f['a']} が {f['b']} に {f['depth_mm']} mm 食い込む（姿勢 {pn}、{f['a']} の座標 {tuple(f['at_mm'])} 付近）")
        if log:
            log(f"{'✓' if not found else '✗'} 公式の外形との照合 [{pn}]: 部品 {sum(i.part in pts for i in insts)} 個、食い込み {len(found)} 組"
                + (f" 例 {found[0]['a']}×{found[0]['b']} {found[0]['depth_mm']} mm" if found else ""))
    if own:
        cache.save()
    return res
