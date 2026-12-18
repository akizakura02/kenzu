"""姿勢の拡大図：干渉や狭いすき間を「その場所だけ」大きく描いて確かめる。

  python -m kenzu view <project.py> <姿勢名> [--focus x0,x1,y0,y1,z0,z1] [--only 名前の一部 ...]
                      [--set 名前=値 ...] [-o 画像.png]

--focus を省くと、干渉している部品どうしの重なりの周り（±25mm）を自動で拡大する。
干渉している部品は赤、立入禁止の領域（kind="zone"）は半透明の橙で描く。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .assembly import CollisionWorld
from .geom import as_shape, to_mesh
from .render import LIGHT  # 日本語フォントの設定も render の読み込み時に済む


def _overlap_boxes(world, insts, hits):
    """干渉している組の重なり部分の範囲。"""
    by = {i.name: i for i in insts}
    out = []
    for h in hits:
        a, b = by[h["a"]], by[h["b"]]
        m = world.placed(a) ^ world.placed(b)
        if m.volume() > 0:
            bb = np.array(m.bounding_box(), dtype=float)       # (xmin, ymin, zmin, xmax, ymax, zmax)
            out.append((bb[:3], bb[3:]))
    return out


def view_pose(prj, pose_name, out_path, focus=None, only=None, overrides=None, margin=25.0, log=print):
    for k, v in (overrides or {}).items():
        prj.p.set(k, v)
    pose = prj.poses[pose_name]
    shapes = {n: as_shape(d.fn(prj.p)) for n, d in prj.parts.items()}
    insts = [i for i in prj.layout_fn(prj.p, pose) if i.part in shapes and prj.parts[i.part].kind != "mass"]
    world = CollisionWorld({n: to_mesh(s, tol=0.05, ang=0.2) for n, s in shapes.items()})
    hits, _ = world.check(insts, ignore=prj.pose_ignore, tol_mm3=1.0)
    for h in hits:
        log(f"  干渉 {h['a']} × {h['b']}: {h['overlap_mm3']} mm³")
    if focus is None:
        boxes = _overlap_boxes(world, insts, hits)
        if boxes:
            lo = np.min([b[0] for b in boxes], axis=0) - margin
            hi = np.max([b[1] for b in boxes], axis=0) + margin
            # 最初の重なりを中心に（離れた場所の干渉が複数あると図が広がりすぎるため）
            lo0, hi0 = boxes[0]
            c = (lo0 + hi0) / 2
            lo, hi = c - margin * 1.6, c + margin * 1.6
            focus = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    bad = {h["a"] for h in hits} | {h["b"] for h in hits}
    meshes = {n: to_mesh(s, tol=0.05, ang=0.2) for n, s in shapes.items()}
    polys, cols = [], []
    for i in insts:
        if only and not any(o in i.name for o in only):
            continue
        if prj.parts[i.part].kind == "mass":
            continue
        d = prj.parts[i.part]
        m = meshes[i.part].copy()
        m.apply_transform(i.M)
        if focus is not None:
            f = np.array(focus).reshape(3, 2)
            lo_m, hi_m = m.bounds
            if np.any(lo_m > f[:, 1]) or np.any(hi_m < f[:, 0]):
                continue
            for ax_ in range(3):                      # 拡大範囲の 6 面で切り取る（ふたはしない＝断面が見える）
                nrm = np.zeros(3); nrm[ax_] = 1.0
                org = np.zeros(3); org[ax_] = f[ax_, 0]
                m = m.slice_plane(org, nrm)
                if m is None or len(m.faces) == 0:
                    break
                org[ax_] = f[ax_, 1]
                m = m.slice_plane(org, -nrm)
                if m is None or len(m.faces) == 0:
                    break
            if m is None or len(m.faces) == 0:
                continue
        t = m.triangles
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        k = np.abs(n @ LIGHT) * 0.6 + 0.4
        if i.name in bad:
            base, alpha = np.array(to_rgb("#d62728")), 1.0
        elif d.kind == "zone":
            base, alpha = np.array(to_rgb("#ff9900")), 0.35
        else:
            base, alpha = np.array(to_rgb(d.color)), 1.0
        c = np.clip(base[None, :] * k[:, None], 0, 1)
        polys.append(t)
        cols.append(np.hstack([c, np.full((len(c), 1), alpha)]))
    if not polys:
        raise SystemExit("描く部品がありません（--focus / --only を確認）")
    tris, cols = np.concatenate(polys), np.concatenate(cols)
    fig = plt.figure(figsize=(14, 11))
    if focus is not None:
        f = np.array(focus).reshape(3, 2)
        lo, hi = f[:, 0], f[:, 1]
    else:
        lo, hi = tris.reshape(-1, 3).min(0), tris.reshape(-1, 3).max(0)
    c, r = (lo + hi) / 2, (hi - lo).max() / 2
    views = [(22, -55, "斜め前から"), (0, -90, "横から（左側面）"), (0, 0, "正面から"), (89.9, -90, "真上から")]
    for k, (el, az, t) in enumerate(views):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, edgecolors="none"))
        ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
        ax.set_box_aspect((1, 1, 1)); ax.set_proj_type("ortho"); ax.view_init(el, az)
        ax.set_xlabel("X 前"); ax.set_ylabel("Y 左"); ax.set_zlabel("Z 上"); ax.tick_params(labelsize=7)
        ax.set_title(t, fontsize=11)
    title = f"姿勢 {pose_name} — {pose.get('_desc', '')}"
    if hits:
        title += "\n干渉: " + ", ".join(f"{h['a']}×{h['b']} {h['overlap_mm3']}mm³" for h in hits[:4])
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=90)
    plt.close(fig)
    return hits
