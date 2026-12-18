"""自動検査：形状の健全性・印刷性（オーバーハング/ブリッジ）・干渉とすき間。"""
from __future__ import annotations

import math
from functools import lru_cache

import logging

import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .geom import section_z


# ------------------------------------------------------------
# 形状の健全性
# ------------------------------------------------------------
def solid_health(shape, mesh: trimesh.Trimesh) -> dict:
    bb = shape.bounding_box()
    solids = len(shape.solids())
    return {
        "brep_valid": bool(shape.is_valid),
        "solids": solids,
        "watertight": bool(mesh.is_watertight),
        "volume_mm3": round(float(shape.volume), 2),
        "bbox_mm": [round(bb.size.X, 3), round(bb.size.Y, 3), round(bb.size.Z, 3)],
        "triangles": int(len(mesh.faces)),
        "ok": bool(shape.is_valid and mesh.is_watertight and solids >= 1),
    }


# ------------------------------------------------------------
# 印刷性：オーバーハングとブリッジ
# ------------------------------------------------------------
logging.getLogger("trimesh").setLevel(logging.ERROR)   # 標本数の警告などを黙らせる


def _true_runs(flags) -> int:
    """閉じた輪郭に沿った真偽列で、True が連続する区間の数（輪の端はつながっているとみなす）。"""
    f = list(flags)
    if not f or not any(f):
        return 0
    if all(f):
        return 1
    k = f.index(False)
    f = f[k:] + f[:k]
    return sum(1 for i, v in enumerate(f) if v and not f[i - 1])


def overhang_analysis(mesh: trimesh.Trimesh, max_overhang_deg=50.0, ok_overhang_mm=2.0,
                      max_bridge_mm=15.0, layer_mm=0.2, bed_tol=0.05) -> dict:
    """下向きの面を調べ、サポートが必要な場所を見つける。

    - 鉛直から max_overhang_deg より寝ている下向きの面を「張り出し面」とし、つながった領域ごとに評価。
    - 各領域で「1 層下にある材料から、どこまで水平に離れているか」= 支えなし距離 を測る。
        * 支えなし距離 ≤ ok_overhang_mm            → OK（小さな張り出し）
        * 水平面で、周囲の大部分が下の材料に乗っているか、離れた 2 か所以上で支えられていて、
          スパン（≒支えなし距離×2）≤ max_bridge_mm → ブリッジ（サポート不要・要注意）
        * それ以外                                  → サポートが必要
    """
    n = mesh.face_normals
    tri = mesh.triangles
    zmin_tri = tri[:, :, 2].min(axis=1)
    theta = np.degrees(np.arcsin(np.clip(-n[:, 2], -1, 1)))  # 鉛直=0°, 真下向き=90°
    on_bed = tri[:, :, 2].max(axis=1) < bed_tol
    cand = np.where((theta > max_overhang_deg + 1e-6) & ~on_bed)[0]

    cache = {}
    zv = np.unique(mesh.vertices[:, 2])

    def off_vertex(z):
        """断面の高さがメッシュの頂点とぴったり重なると輪郭が途切れることがあるので、少しだけ下へずらす"""
        for _ in range(40):
            i = np.searchsorted(zv, z)
            near = min((abs(zv[j] - z) for j in (i - 1, i) if 0 <= j < len(zv)), default=1.0)
            if near > 1e-3:
                break
            z -= 2.3e-3
        return z

    def support(z):
        key = round(z, 3)
        if key not in cache:
            cache[key] = section_z(mesh, off_vertex(z)) if z > 1e-6 else None  # None = ベッド
        return cache[key]

    regions = []
    if len(cand):
        cset = set(cand.tolist())
        adj = [e for e in mesh.face_adjacency if e[0] in cset and e[1] in cset]
        comps = trimesh.graph.connected_components(adj, nodes=cand, min_len=1)
        for comp in comps:
            comp = np.asarray(comp)
            poly = unary_union([Polygon(t[:, :2]).buffer(1e-4) for t in tri[comp] if Polygon(t[:, :2]).area > 1e-9])
            if poly.is_empty:
                continue
            z0 = float(zmin_tri[comp].min())
            z_base = z0 - layer_mm
            sup = support(z_base)
            area = float(poly.area)
            if sup is None:  # ベッドのすぐ上
                max_d, anchored = 0.0, 1.0
            else:
                pts = np.vstack([tri[comp].reshape(-1, 3)[:, :2], tri[comp].mean(axis=1)[:, :2]])
                # 面の内部も見る（大きい三角形の中央が離れている場合）
                minx, miny, maxx, maxy = poly.bounds
                step = max(0.5, max(maxx - minx, maxy - miny) / 40)
                gx, gy = np.meshgrid(np.arange(minx, maxx + step, step), np.arange(miny, maxy + step, step))
                grid = [p for p in zip(gx.ravel(), gy.ravel()) if poly.contains(Point(p))]
                if grid:
                    pts = np.vstack([pts, np.array(grid)])
                max_d = max(0.0 if sup.contains(Point(p)) else sup.distance(Point(p)) for p in pts)
                # 輪郭のうち、下の材料に乗っている割合
                bnd = poly.boundary
                L = bnd.length
                ns = max(20, int(L / 0.5))
                samples = [bnd.interpolate(i / ns, normalized=True) for i in range(ns)]
                flags = [sup.distance(s) < 0.3 for s in samples]
                anchored = float(np.mean(flags))
                runs = _true_runs(flags)
            flat = bool(np.percentile(theta[comp], 50) > 80)
            if sup is None:
                runs = 1
            # ブリッジ：水平で、周囲の大部分が乗っている（穴の天井など）か、
            # 離れた 2 か所以上で支えられている（薄い壁の窓の上など）
            bridged = anchored >= 0.6 or runs >= 2
            if max_d <= ok_overhang_mm:
                verdict = "ok"
                label = "OK（小さな張り出し）"
            elif flat and bridged and 2 * max_d <= max_bridge_mm:
                verdict = "bridge"
                label = f"ブリッジ（スパン 約{2 * max_d:.1f}mm）"
            else:
                verdict = "support"
                label = "サポートが必要"
            regions.append({
                "z_mm": round(z0, 3), "area_mm2": round(area, 2), "max_unsupported_mm": round(max_d, 2),
                "anchored_ratio": round(anchored, 2), "max_angle_deg": round(float(theta[comp].max()), 1),
                "verdict": verdict, "label": label, "faces": comp.tolist(),
            })
    needs = [r for r in regions if r["verdict"] == "support"]
    return {
        "ok": len(needs) == 0,
        "needs_support": len(needs),
        "bridges": sum(r["verdict"] == "bridge" for r in regions),
        "small_overhangs": sum(r["verdict"] == "ok" for r in regions),
        "regions": regions,
        "settings": dict(max_overhang_deg=max_overhang_deg, ok_overhang_mm=ok_overhang_mm,
                         max_bridge_mm=max_bridge_mm, layer_mm=layer_mm),
    }


# ------------------------------------------------------------
# 薄い壁
# ------------------------------------------------------------
def thin_walls(mesh: trimesh.Trimesh, limit_mm=0.8, samples=12000, parallel=0.9, cluster_mm=4.0, min_points=3) -> dict:
    """表面から内側へ光線を飛ばし、反対側の面までの距離（肉厚）を測る。

    - 反対側の面がほぼ平行（法線の内積 < −parallel）なときだけ数える。
      → 穴が斜めに抜ける角（くさび状の尖り）は数えず、「薄い板・薄皮」だけを拾う。
    - limit_mm 未満の点を cluster_mm 以内でまとめ、min_points 点以上の塊を「薄い壁」として返す。
    """
    pts, fi = trimesh.sample.sample_surface_even(mesh, samples, radius=0.3, seed=0)      # 毎回同じ点（結果が揺れない）
    nrm = mesh.face_normals[fi]
    origins = pts - nrm * 0.01
    locs, idx_ray, idx_tri = mesh.ray.intersects_location(origins, -nrm, multiple_hits=False)
    d = np.full(len(pts), np.inf)
    dist = np.linalg.norm(locs - origins[idx_ray], axis=1)
    par = np.einsum("ij,ij->i", mesh.face_normals[idx_tri], nrm[idx_ray]) < -parallel
    d[idx_ray[par]] = dist[par]
    bad = np.where(d < limit_mm)[0]
    clusters = []
    for i in bad:
        for c in clusters:
            if np.linalg.norm(pts[i] - c["at"]) < cluster_mm:
                c["points"] += 1
                c["min_mm"] = min(c["min_mm"], float(d[i]))
                break
        else:
            clusters.append({"at": pts[i].copy(), "points": 1, "min_mm": float(d[i])})
    spots = [{"at_mm": [round(float(v), 2) for v in c["at"]], "min_mm": round(c["min_mm"], 2), "points": c["points"]}
             for c in clusters if c["points"] >= min_points]
    finite = d[np.isfinite(d)]
    return {"ok": not spots, "limit_mm": limit_mm, "spots": sorted(spots, key=lambda c: c["min_mm"]),
            "min_mm": round(float(finite.min()), 2) if len(finite) else None}


# ------------------------------------------------------------
# 干渉とすき間
# ------------------------------------------------------------
def interference(a, b, tol_mm3=1e-3) -> dict:
    """2 つの形状の重なり体積と最小距離。接触（距離 0・重なり 0）は干渉に数えない。"""
    try:
        inter = a & b
        vol = float(sum(s.volume for s in inter.solids())) if inter is not None else 0.0
    except Exception as e:  # 境界演算の失敗は「判定不能」として残す
        return {"ok": False, "overlap_mm3": None, "min_distance_mm": None, "error": str(e)}
    try:
        dist = float(a.distance_to(b)) if vol <= tol_mm3 else 0.0
    except Exception:
        dist = None
    return {
        "ok": vol <= tol_mm3,
        "overlap_mm3": round(vol, 4),
        "min_distance_mm": None if dist is None else round(dist, 3),
        "contact": vol <= tol_mm3 and dist is not None and dist < 1e-3,
    }
