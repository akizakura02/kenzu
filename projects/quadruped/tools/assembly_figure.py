"""組立手順の図（差し込む向きに部品を離して描く）。project.py の _assembly_steps と同じ動きを使うので、設計を変えても図がずれない。
  python projects/quadruped/tools/assembly_figure.py [出力.png]      （PyVista が必要）
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from kenzu.build import load_project          # noqa: E402
from kenzu.geom import as_shape, to_mesh      # noqa: E402
from kenzu import render                      # noqa: E402,F401  （日本語フォントの設定）
import matplotlib                            # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt              # noqa: E402
import pyvista as pv                         # noqa: E402

pv.OFF_SCREEN = True
prj = load_project(HERE.parent / "project.py")
p = prj.p
by = {i.name: i for i in prj.layout_fn(p, {leg: (0, 0, 0) for leg in ("FL", "FR", "RL", "RR")})}
meshes = {}


def add(pl, name, off=(0, 0, 0)):
    inst = by[name]
    if inst.part not in meshes:
        meshes[inst.part] = to_mesh(as_shape(prj.parts[inst.part].fn(p)), tol=0.05, ang=0.2)
    m = pv.wrap(meshes[inst.part].copy()).transform(inst.M, inplace=False).translate(off, inplace=False)
    c = {"servo": "#4a4a4a", "foot_cap": "#222222", "chassis": "#c8c8c8"}.get(inst.part, prj.parts[inst.part].color)
    pl.add_mesh(m, color=c, ambient=0.28, diffuse=0.72)
    pl.add_mesh(m.extract_feature_edges(30, boundary_edges=False), color="#222222", line_width=1.2)
    return m


L = "FL_"
leg = ["shoulder", "H", "thigh", "K", "shank", "foot"]
# (題, 動かす部品, 受ける部品, 離す向きと量, 見る向き, 締めるねじ)
PANELS = [
    ("1. ひざサーボを太ももへ（前から）", ["K"], ["thigh"], (62, 0, 0), (1.1, -0.9, 0.5), "M2×10 ×4（サーボの穴と合う列）"),
    ("2. すねをひざサーボへ（下から）", ["shank"], ["thigh", "K"], (0, 0, -42), (1.1, -0.9, 0.35), "M3×6 ×8"),
    ("3. 太ももを股サーボへ（下から）", ["thigh", "K", "shank"], ["H"], (0, 0, -42), (1.1, -0.9, 0.35), "M3×6 ×8"),
    ("4. 肩を外転サーボへ（外側から）", ["shoulder"], ["A"], (0, 46, 0), (0.9, -1.1, 0.6), "M3×6 ×8"),
    ("5. 股サーボと脚を肩の袋へ（下から）", ["H", "thigh", "K", "shank", "foot"], ["shoulder", "A"], (0, 0, -38), (0.9, -1.1, 0.35),
     "M2×6 ×4（内側は肩の丸穴から）。足先のゴムは差し込むだけ"),
    ("6. 脚ひと組を胴体のトンネルへ（横から）", ["A"] + leg, None, (0, 62, 0), (1.0, 1.15, 0.6), "鼻先から M2×6 ×2"),
]
shots = []
for title, mov, fix, off, view, note in PANELS:
    pl = pv.Plotter(off_screen=True, window_size=(900, 760))
    pl.set_background("white")
    pl.enable_anti_aliasing("ssaa")
    ms = [add(pl, L + n, off) for n in mov]
    if fix is None:
        fx = [add(pl, "chassis")]
    else:
        fx = [add(pl, L + n) for n in fix]
    u = -np.array(off, float) / np.linalg.norm(off)
    v = np.array(view, float)
    right = np.cross(-v, (0, 0, 1))
    right /= np.linalg.norm(right)
    # 矢印は、動かす部品の右わき（画面上）に描く
    pts = np.vstack([m.points for m in ms])
    side = right * ((pts @ right).max() - np.mean(pts @ right) + 14)
    pl.add_mesh(pv.Arrow(start=np.array(ms[0].center) + side + (20.0 * v / np.linalg.norm(v)) - u * 17, direction=u, scale=34, tip_length=0.4, tip_radius=0.17, shaft_radius=0.07),
                color="#d62728", ambient=0.5)
    f = np.mean([m.center for m in ms + (fx if fix else [])], axis=0)
    pl.camera_position = [tuple(f + np.array(view) * 600), tuple(f), (0, 0, 1)]
    pl.enable_parallel_projection()
    pl.reset_camera()
    pl.camera.zoom(1.0)
    shots.append((title, note, pl.screenshot(return_img=True)))
    pl.close()
fig, axes = plt.subplots(2, 3, figsize=(16, 10.2))
for ax, (title, note, img) in zip(axes.ravel(), shots):
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(title, fontsize=13)
    ax.text(0.5, -0.02, "ねじ: " + note, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color="#444")
fig.tight_layout(h_pad=2.0)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "out" / "img" / "assembly_steps.png"
fig.savefig(out, dpi=100)
print(out)
