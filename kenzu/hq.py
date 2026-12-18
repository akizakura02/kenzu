"""見た目のよい組立図（PyVista でオフスクリーン描画）。PyVista が無ければ何もしない。

  python -m kenzu render <project.py> <姿勢名> [-o 画像.png] [--view iso|front|side|top|back|iso_back]
                        [--hide 名前の一部 ...] [--ghost 名前の一部 ...] [--zones] [--size 1600x1100]

- --hide  : インスタンス名に含まれる文字列で非表示（例: top_cover で天板を外して中を見る）
- --ghost : 半透明で描く（例: chassis で胴体を透かす）
- --zones : 立入禁止領域（配線・ねじ頭）も描く
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .geom import as_shape, to_mesh

VIEWS = {
    "iso": (np.array([1.0, -1.25, 0.8]), (0, 0, 1)),
    "iso_back": (np.array([-1.0, -1.25, 0.8]), (0, 0, 1)),
    "front": (np.array([1.0, 0.0, 0.0]), (0, 0, 1)),
    "back": (np.array([-1.0, 0.0, 0.0]), (0, 0, 1)),
    "side": (np.array([0.0, -1.0, 0.0]), (0, 0, 1)),
    "top": (np.array([0.0, 0.0, 1.0]), (1, 0, 0)),
    "bottom": (np.array([0.0, 0.0, -1.0]), (1, 0, 0)),
}


def available() -> bool:
    try:
        import pyvista  # noqa: F401
        return True
    except Exception:
        return False


def _pv_mesh(tm):
    import pyvista as pv
    faces = np.hstack([np.full((len(tm.faces), 1), 3), tm.faces]).astype(np.int64).ravel()
    return pv.PolyData(np.asarray(tm.vertices, dtype=float), faces)


def render_pose(prj, pose_name, out_path, view="iso", hide=(), ghost=(), zones=False, size=(1600, 1100),
                title=None, insts=None, shapes=None, parallel=False, zoom=1.0, focus=None):
    import pyvista as pv
    pv.OFF_SCREEN = True
    pose = prj.poses[pose_name] if pose_name else {}
    if shapes is None:
        shapes = {n: as_shape(d.fn(prj.p)) for n, d in prj.parts.items()}
    if insts is None:
        insts = [i for i in prj.layout_fn(prj.p, pose) if i.part in shapes]
    cache = {}
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    pts = []
    for i in insts:
        d = prj.parts[i.part]
        if d.kind == "mass" or (d.kind == "zone" and not zones):
            continue
        if any(h in i.name for h in hide):
            continue
        if i.part not in cache:
            cache[i.part] = to_mesh(shapes[i.part], tol=0.08, ang=0.2)
        m = cache[i.part].copy()
        m.apply_transform(i.M)
        pm = _pv_mesh(m)
        op = 1.0
        if d.kind == "zone":
            op = 0.35
        if any(g in i.name for g in ghost):
            op = 0.18
        pl.add_mesh(pm, color=d.color if d.kind != "zone" else "#ff9900", opacity=op, smooth_shading=False,
                    specular=0.25, specular_power=12, ambient=0.18, diffuse=0.8)
        if op == 1.0:
            lo = np.minimum(lo, m.bounds[0])
            hi = np.maximum(hi, m.bounds[1])
            pts.append(np.asarray(m.vertices)[::7])
    if focus is not None:
        f = np.asarray(focus, dtype=float).reshape(3, 2)
        lo, hi = f[:, 0], f[:, 1]
    c = (lo + hi) / 2
    r = float(np.linalg.norm(hi - lo)) / 2
    d, up = VIEWS[view]
    d = d / np.linalg.norm(d)
    pl.camera_position = [tuple(c + d * r * 3.2), tuple(c), up]
    flat = parallel or view in ("front", "back", "side", "top", "bottom")
    if flat:
        pl.enable_parallel_projection()
    if focus is None and pts:                                        # 縦長・横長の組立が画面からはみ出すときは、入るところまで引く
        e1 = np.cross(up, d)
        e1 /= np.linalg.norm(e1)
        q = np.concatenate(pts) - c
        k = 1.0 if flat else (r * 3.2) / (r * 3.2 - q @ d)
        need = max(np.abs(q @ np.cross(d, e1) * k).max(), np.abs(q @ e1 * k).max() * size[1] / size[0]) * 1.04
        zoom *= min(1.0, r * 3.2 * (np.sin if flat else np.tan)(np.radians(15.0)) / need)
    pl.camera.zoom(zoom)
    if title:
        pl.add_text(title, position="upper_left", font_size=11, color="black")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pl.screenshot(str(out_path))
    pl.close()
    return out_path


def robot_sheet(path, title, items, size=(760, 1000)):
    """render.robot_sheet の PyVista 版（三角形が多いとき用）。items: [(メッシュ, 4x4 行列, 色, 干渉フラグ)]。干渉部品は赤で描く。"""
    import pyvista as pv
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    pv.OFF_SCREEN = True
    V, F, C, k = [], [], [], 0
    for mesh, M, color, bad in items:
        V.append(np.asarray(mesh.vertices) @ M[:3, :3].T + M[:3, 3])
        F.append(np.asarray(mesh.faces) + k)
        C.append(np.tile(np.round(np.array(to_rgb("#d62728" if bad else color)) * 255).astype(np.uint8), (len(mesh.faces), 1)))
        k += len(mesh.vertices)
    V, F, C = np.concatenate(V), np.concatenate(F), np.concatenate(C)
    pd = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).astype(np.int64).ravel())
    pd.cell_data["rgb"] = C
    lo, hi = V.min(0), V.max(0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    tall = h[2] > 1.4 * max(h[0], h[1]) or h[1] > 1.4 * h[0]
    views = [((1.0, -0.8, 0.45), (0, 0, 1), "斜め前から"), ((0, 1, 0), (0, 0, 1), "左から"), ((1, 0, 0), (0, 0, 1), "正面から"), ((-1, 0.8, 0.45), (0, 0, 1), "斜め後ろから")]
    size = size if tall else (900, 700)
    imgs = []
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    pl.add_mesh(pd, scalars="rgb", rgb=True, smooth_shading=False, specular=0.2, specular_power=12, ambient=0.2, diffuse=0.8)
    pl.enable_parallel_projection()
    R = float(np.linalg.norm(h))
    for v, up, _ in views:
        v = np.asarray(v, float) / np.linalg.norm(v)
        e1 = np.cross(up, v)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(v, e1)
        pl.camera_position = [tuple(c + v * R * 4), tuple(c), up]
        pl.camera.parallel_scale = max(h @ np.abs(e2), (h @ np.abs(e1)) * size[1] / size[0]) * 1.05
        pl.reset_camera_clipping_range()
        pl.render()                                                  # これを呼ばないと、2 枚目からも最初の絵が返る
        imgs.append(pl.screenshot(return_img=True))
    pl.close()
    nr, nc = (1, 4) if tall else (2, 2)
    fig, ax = plt.subplots(nr, nc, figsize=(nc * size[0] / 130, nr * size[1] / 130 + 0.6))
    for a, im, (_, _, t) in zip(ax.ravel(), imgs, views):
        a.imshow(im)
        a.axis("off")
        a.set_title(t, fontsize=11)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def part_views(mesh, color, face_colors=(), views=((28, -60), (89.9, -90), (-89.9, -90)), size=(560, 520)):
    """部品 1 つを何方向かから描いた画像（配列）のリスト。views は matplotlib と同じ (仰角, 方位角)。face_colors: [(面番号, 色), ...]"""
    import pyvista as pv
    from matplotlib.colors import to_rgb
    pv.OFF_SCREEN = True
    C = np.tile(np.round(np.array(to_rgb(color)) * 255).astype(np.uint8), (len(mesh.faces), 1))
    for idx, c in face_colors:
        C[np.asarray(idx, dtype=int)] = np.round(np.array(to_rgb(c)) * 255).astype(np.uint8)
    pd = _pv_mesh(mesh)
    pd.cell_data["rgb"] = C
    lo, hi = mesh.bounds
    c, h = (lo + hi) / 2, (hi - lo) / 2
    R = float(np.linalg.norm(h))
    pl = pv.Plotter(off_screen=True, window_size=size)
    pl.set_background("white")
    pl.add_mesh(pd, scalars="rgb", rgb=True, smooth_shading=False, specular=0.15, ambient=0.25, diffuse=0.75)
    pl.add_mesh(_pv_mesh(mesh).extract_feature_edges(35, boundary_edges=False, non_manifold_edges=False, manifold_edges=False), color="#222222", line_width=1.0)
    pl.enable_parallel_projection()
    out = []
    for el, az in views:
        e, a = np.radians(el), np.radians(az)
        v = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        up = np.array([0, 0, 1.0]) if abs(el) < 80 else np.array([0, 1.0, 0])
        e1 = np.cross(up, v)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(v, e1)
        pl.camera_position = [tuple(c + v * R * 4), tuple(c), tuple(up)]
        pl.camera.parallel_scale = max(h @ np.abs(e2), (h @ np.abs(e1)) * size[1] / size[0]) * 1.08
        pl.reset_camera_clipping_range()
        pl.render()
        out.append(pl.screenshot(return_img=True))
    pl.close()
    return out
