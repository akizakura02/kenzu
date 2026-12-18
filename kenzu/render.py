"""検査用の画像出力（Claude が目で確認するための図）。matplotlib だけで描く。"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .geom import section_vertical, iter_polys

_jp = sorted({f.name for f in fm.fontManager.ttflist if "CJK JP" in f.name or "Noto Sans JP" in f.name or f.name in ("IPAGothic", "Yu Gothic", "Hiragino Sans")}, key=lambda n: (n not in ("Noto Sans CJK JP", "Noto Sans JP"), "Sans" not in n, len(n)))
if _jp:
    plt.rcParams["font.family"] = _jp[0]

LIGHT = np.array([0.35, -0.55, 0.75]) / np.linalg.norm([0.35, -0.55, 0.75])
VERDICT_COLOR = {"support": "#d62728", "bridge": "#ffb000", "ok": "#2ca02c"}


def _shade(mesh, base, face_colors=None):
    """face_colors: [(面番号の配列, 色), ...]"""
    n = mesh.face_normals
    k = np.clip(n @ LIGHT, 0, 1) * 0.6 + 0.4
    cols = np.tile(np.array(to_rgb(base)), (len(n), 1))
    for idx, c in (face_colors or []):
        cols[np.asarray(idx, dtype=int)] = to_rgb(c)
    return np.clip(cols * k[:, None], 0, 1)


def _draw3d(ax, meshes, elev=28, azim=-60, title=""):
    allv = []
    for mesh, color, fc in meshes:
        pc = Poly3DCollection(mesh.triangles, facecolors=_shade(mesh, color, fc), edgecolors="none")
        ax.add_collection3d(pc)
        allv.append(mesh.vertices)
    v = np.vstack(allv)
    lo, hi = v.min(0), v.max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.05
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1)); ax.set_proj_type("ortho"); ax.view_init(elev, azim)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=10)


def _fill(ax, geom, color, alpha=1.0, **kw):
    for p in iter_polys(geom):
        xs, ys = p.exterior.xy
        ax.fill(xs, ys, color=color, alpha=alpha, lw=0, **kw)
        for h in p.interiors:
            hx, hy = h.xy
            ax.fill(hx, hy, color="white", lw=0)


def part_sheet(path, name, mesh, color, overhang=None, title=""):
    """部品 1 つ：印刷の向きの立体（張り出し面を色分け）・真上・真下・断面。"""
    fcs = [(r["faces"], VERDICT_COLOR[r["verdict"]]) for r in (overhang or {}).get("regions", [])]
    fig = plt.figure(figsize=(15, 4.6))
    views = [(28, -60, "印刷の向き（赤=要サポート\n橙=ブリッジ 緑=小さな張り出し）"),
             (89.9, -90, "真上から"), (-89.9, -90, "真下から（ベッド面）")]
    imgs = None
    from . import hq
    if hq.available():                                                # matplotlib の立体図は遅く、面の前後も乱れやすい → PyVista があれば任せる
        imgs = hq.part_views(mesh, color, fcs, [v[:2] for v in views])
    for i, (el, az, t) in enumerate(views):
        if imgs is not None:
            ax = fig.add_subplot(1, 4, i + 1)
            ax.imshow(imgs[i]); ax.axis("off"); ax.set_title(t, fontsize=10)
            continue
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        _draw3d(ax, [(mesh, color, fcs)], elev=el, azim=az, title=t)
    ax = fig.add_subplot(144)
    _fill(ax, section_vertical(mesh, 0), color)
    ax.axhline(0, color="k", lw=1.5)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.set_title("断面（XZ 面, 黒線=ベッド）", fontsize=10)
    ax.tick_params(labelsize=7)
    fig.suptitle(title or name, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def motion_sheet(path, title, frames, cols=4):
    """動きの各状態の断面。frames: [{label, polys: [(geom, color)], overlap, ok}]"""
    n = len(frames)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.0 * rows), squeeze=False)
    xs, ys = [], []
    for f in frames:
        for g, _ in f["polys"]:
            if not g.is_empty:
                b = g.bounds; xs += [b[0], b[2]]; ys += [b[1], b[3]]
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis("off"); continue
        f = frames[i]
        for g, col in f["polys"]:
            _fill(ax, g, col, alpha=0.85)
        if f.get("overlap") is not None and not f["overlap"].is_empty:
            _fill(ax, f["overlap"], "#d62728")
        ax.set_xlim(min(xs) - 1, max(xs) + 1); ax.set_ylim(min(ys) - 1, max(ys) + 1)
        ax.set_aspect("equal"); ax.grid(alpha=0.25); ax.tick_params(labelsize=6)
        ax.set_title(("OK " if f["ok"] else "NG 干渉 ") + f["label"], fontsize=9,
                     color="black" if f["ok"] else "#d62728")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def assembly_sheet(path, title, items, section_angle=0.0):
    """組立：立体（2方向）と、Z 軸を含む断面。items: [(mesh, color, name)]"""
    fig = plt.figure(figsize=(14, 4.8))
    ax = fig.add_subplot(131, projection="3d")
    _draw3d(ax, [(m, c, None) for m, c, _ in items], title="組立（上から斜め）")
    ax = fig.add_subplot(132, projection="3d")
    _draw3d(ax, [(m, c, None) for m, c, _ in items], elev=-25, azim=-60, title="組立（下から斜め）")
    ax = fig.add_subplot(133)
    for m, c, nm in items:
        _fill(ax, section_vertical(m, section_angle), c, alpha=0.85)
        ax.plot([], [], color=c, lw=6, label=nm)
    ax.legend(fontsize=8, loc="best")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.tick_params(labelsize=7)
    ax.set_title(f"断面（Z 軸を含む {section_angle:.0f}° の面）", fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def robot_sheet(path, title, items, views=None):
    """多部品の組立図。items: [(ローカルのメッシュ, 4x4 行列, 色, 干渉フラグ)]。干渉部品は赤で描く。"""
    if views is None and sum(len(m.faces) for m, *_ in items) > 150000:      # 大きな組立は matplotlib では遅すぎる → PyVista があれば任せる
        from . import hq
        if hq.available():
            return hq.robot_sheet(path, title, items)
    tris, cols = [], []
    for mesh, M, color, bad in items:
        t = mesh.triangles @ M[:3, :3].T + M[:3, 3]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        k = np.abs(n @ LIGHT) * 0.6 + 0.4          # 鏡像部品でも暗くならないよう両面で陰影
        base = np.array(to_rgb("#d62728" if bad else color))
        tris.append(t)
        cols.append(np.clip(base[None, :] * k[:, None], 0, 1))
    tris = np.concatenate(tris)
    cols = np.concatenate(cols)
    views = views or [(22, -55, "斜め前から"), (0, -90, "横から（左側面）"), (0, 0, "正面から"), (89.9, -90, "真上から")]
    fig = plt.figure(figsize=(16, 9.5))
    lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2 * 1.02
    for k, (el, az, t) in enumerate(views):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, edgecolors="none"))
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1)); ax.set_proj_type("ortho"); ax.view_init(el, az)
        ax.set_xlabel("X 前"); ax.set_ylabel("Y 左"); ax.set_zlabel("Z 上"); ax.tick_params(labelsize=6)
        ax.set_title(t, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
