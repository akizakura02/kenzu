"""可動範囲の探索: 姿勢の値を 1 つだけ少しずつ動かし、部品どうしが最初に当たる角度を探す。

  python -m kenzu rom <project.py> <値の名前> [--pose 基準の姿勢] [--to 下限,上限] [--step 刻み]

値の名前は姿勢の辞書のキー。値がタプルなら「キー.番号」（例: LL.3 = 左脚の 4 番目の関節）。
基準の姿勢の値から両側へ動かし、当たる直前の値と、当たった部品の組を返す。結果は LIMITS などに写して使う。
"""
from __future__ import annotations

import copy

import numpy as np

from .assembly import CollisionWorld


def _get(pose, key):
    k, _, i = key.partition(".")
    if k not in pose:
        raise KeyError(f"姿勢に '{k}' がありません（候補: {', '.join(x for x in pose if not x.startswith('_'))}）")
    return float(pose[k][int(i)]) if i else float(pose[k])


def _set(pose, key, v):
    k, _, i = key.partition(".")
    q = copy.copy(pose)
    if i:
        t = list(q[k])
        t[int(i)] = v
        q[k] = type(pose[k])(t) if isinstance(pose[k], tuple) else t
    else:
        q[k] = v
    return q


def sweep(prj, key, pose="stand", lo=-180.0, hi=180.0, step=2.0, ignore=None, cache=None, log=None):
    """key を基準の値から lo と hi へ動かし、両側で最初に当たる値を調べる。
    戻り値: {"base", "free": (下側で当たらない端, 上側で当たらない端), "hit_lo"/"hit_hi": 当たった値と組 or None}"""
    from .build import make_shapes
    base = prj.poses[pose] if isinstance(pose, str) else pose
    v0 = _get(base, key)
    insts0 = prj.layout_fn(prj.p, base)
    names = sorted({i.part for i in insts0 if prj.parts[i.part].kind != "mass"})
    shapes, keys, cache = make_shapes(prj, cache, names)
    from .build import _coll_mesh
    world = CollisionWorld({n: _coll_mesh(cache, keys[n], s) for n, s in shapes.items()})
    ign = prj.pose_ignore if ignore is None else ignore
    c = cache if cache.enabled else None

    def hits_at(v):
        I = [i for i in prj.layout_fn(prj.p, _set(base, key, v)) if i.part in shapes]
        h, _ = world.check(I, ignore=ign, tol_mm3=1.0, cache=c, keys=keys)
        return sorted(h, key=lambda x: -x["overlap_mm3"])

    out = {"key": key, "pose": pose if isinstance(pose, str) else "", "base": v0, "start_hits": hits_at(v0)}
    for side, end in (("lo", lo), ("hi", hi)):
        d = step if end > v0 else -step
        last, hit = v0, None
        g0 = (np.floor(v0 / step) + 1) * step if d > 0 else (np.ceil(v0 / step) - 1) * step     # きりのよい値（step の倍数）で調べる
        for v in np.arange(g0, end + d * 0.5, d):
            v = float(round(v, 6))
            h = hits_at(v)
            if h:
                hit = {"value": v, "pairs": h[:6]}
                break
            last = v
        out["hit_" + side] = hit
        out[side] = last
        if log:
            log(f"  {key} {'下' if side == 'lo' else '上'}側: {v0:+g} → {last:+g} まで当たらない"
                + (f"、{hit['value']:+g} で " + "; ".join(f"{p['a']}×{p['b']} {p['overlap_mm3']}mm³" for p in hit["pairs"][:3]) if hit else f"（{end:+g} まで調べた）"))
    cache.save()
    return out
