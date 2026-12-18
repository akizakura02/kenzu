"""胴体内の部品配置図（上から・横から）。モデルの配置から寸法を取って描く。
  python projects/quadruped/tools/layout_figure.py [出力.png]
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
from matplotlib.patches import Rectangle, Polygon as MPoly   # noqa: E402

prj = load_project(HERE.parent / "project.py")
p = prj.p
insts = prj.layout_fn(p, prj.poses["stand"])
shapes = {}


def bbox(inst):
    if inst.part not in shapes:
        shapes[inst.part] = to_mesh(as_shape(prj.parts[inst.part].fn(p)), tol=0.1, ang=0.3)
    m = shapes[inst.part].copy()
    m.apply_transform(inst.M)
    return m.bounds


LABELS = {
    "battery": ("電池 3S 2200mAh\n105×34.5×26", "#2a6496"),
    "pi4": ("Raspberry Pi 4\n85×56（＋冷却 高さ 21）", "#27774a"),
    "driver_L": ("サーボドライバ L\n42×33（側壁に縦置き）", "#6f3fa8"),
    "driver_R": ("サーボドライバ R", "#6f3fa8"),
    "buck": ("降圧 12V→5V\n50×28×15（側壁）", "#444444"),
    "power_sw": ("電源スイッチ\n（Φ12 穴）", "#777777"),
    "usb_plugs": ("USB プラグの\n空間", "#e69f00"),
    "imu": ("IMU\nBNO085", "#c0392b"),
    "camera": ("カメラ", "#111111"),
}
by = {i.name: i for i in insts}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 8.2), gridspec_kw={"width_ratios": [1.25, 1]})

# ---- 上から
bx, byw = p.body_x, p.body_y
ax1.add_patch(Rectangle((-bx, -byw), 2 * bx, 2 * byw, fill=False, lw=2, ec="#555"))
ax1.add_patch(Rectangle((-bx + p.wall, -byw + p.wall), 2 * (bx - p.wall), 2 * (byw - p.wall), fill=False, lw=0.8, ec="#999", ls="--"))
nose = p.hip_x + p.sv_hz + p.nose_t
for sx in (-1, 1):
    ax1.add_patch(Rectangle((min(sx * bx, sx * nose), -p.nose_y), abs(nose - bx), 2 * p.nose_y, fc="#ddd", ec="#777"))
for leg in ("FL", "FR", "RL", "RR"):
    lo, hi = bbox(by[f"{leg}_A"])
    ax1.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fc="#333", ec="k", alpha=0.85))
    ax1.text((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, "外転\nサーボ", color="w", ha="center", va="center", fontsize=8)
order = ["battery", "imu", "pi4", "usb_plugs", "driver_L", "driver_R", "buck", "power_sw", "camera"]
label_at = {"battery": (-20, -9), "pi4": (16, 4), "usb_plugs": (-54, 10), "imu": None, "driver_L": None, "driver_R": None, "buck": None,
            "power_sw": None, "camera": "skip"}
for name in order:
    lo, hi = bbox(by[name])
    lab, col = LABELS[name]
    lower = name in ("battery",)
    ax1.add_patch(Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fc=col, ec="k", alpha=0.35 if name == "pi4" else 0.6,
                            ls="--" if lower else "-", lw=1.2))
    pos = label_at.get(name)
    if pos == "skip":
        continue
    if name == "battery":
        lab = "電池（下の段）\n105×34.5×26"
    cx, cy = pos if pos else ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    ax1.text(cx, cy, lab, ha="center", va="center", fontsize=8.5, color="k",
             bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
ax1.plot(60.0, 0.0, "o", ms=5, color="#2a6496")
ax1.add_patch(Rectangle((-54, -18), 108, 36, fill=False, ec="#2a6496", ls=":", lw=1.2))
ax1.text(8, -32.5, "底の電池ぶた（開口 108×36、● がねじ。後ろは爪）", ha="center", va="center", fontsize=7.5, color="#2a6496",
         bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
ax1.annotate("", xy=(-bx, -byw - 9), xytext=(bx, -byw - 9), arrowprops=dict(arrowstyle="<->"))
ax1.text(0, -byw - 15, f"胴体 {2 * bx:.0f} mm（鼻を含め {2 * nose:.0f} mm）", ha="center", fontsize=9)
ax1.annotate("", xy=(bx + 6, -byw), xytext=(bx + 6, byw), arrowprops=dict(arrowstyle="<->"))
ax1.text(bx + 9, 0, f"{2 * byw:.0f} mm", rotation=90, va="center", fontsize=9)
ax1.annotate("前", xy=(nose + 14, 32), xytext=(nose - 14, 32), fontsize=10, va="center",
             arrowprops=dict(arrowstyle="->"))
ax1.text(nose + 2, -23, "カメラ", fontsize=8.5, ha="left")
ax1.set_xlim(-nose - 10, nose + 24)
ax1.set_ylim(-byw - 22, byw + 50)
ax1.set_aspect("equal")
ax1.set_title("上から（天板を外した状態）。点線＝下の段（電池）", fontsize=11)
ax1.set_xlabel("x 前 [mm]"); ax1.set_ylabel("y 左 [mm]")
ax1.grid(alpha=0.25)

# ---- 横から（中心の縦断面に、側壁の部品も重ねる）
ax2.add_patch(Rectangle((-bx, p.floor_z), 2 * bx, p.top_z - p.floor_z, fill=False, lw=2, ec="#555"))
ax2.add_patch(Rectangle((-bx, p.top_z), 2 * bx, 2.5, fc="#ccc", ec="#777"))
ax2.text(0, p.top_z + 6, "天板（通気スリット）", ha="center", fontsize=8.5)
ax2.add_patch(Rectangle((-63, p.floor_z - 3), 129, 3, fc="#9ab", ec="#567"))
ax2.text(0, p.floor_z - 8, "電池ぶた（底から）", ha="center", fontsize=8.5)
for sx in (-1, 1):
    ax2.add_patch(Rectangle((min(sx * bx, sx * nose), p.floor_z), abs(nose - bx), p.sv_hy + p.bridge_gap + p.roof_t - p.floor_z, fc="#ddd", ec="#777"))
    ax2.add_patch(Rectangle((sx * p.hip_x - p.sv_hz, -12.4), 2 * p.sv_hz, 24.8, fc="#333", ec="k", alpha=0.85))
    ax2.text(sx * p.hip_x, 0, "外転\nサーボ", color="w", ha="center", va="center", fontsize=8)
center_items = {"battery": ("電池", (8, -14)), "pi4": ("Raspberry Pi 4（＋冷却）", (16, 14)), "usb_plugs": ("USB\nプラグ", (-54, 13)),
                "imu": ("IMU", (64, 3)), "camera": ("カメラ", (116, 52))}
for name, (lab, (tx, tz)) in center_items.items():
    lo, hi = bbox(by[name])
    col = LABELS[name][1]
    ax2.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fc=col, ec="k", alpha=0.45))
    ax2.text(tx, tz, lab, ha="center", va="center", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
wall_items = {"driver_L": ("ドライバ（左右の側壁）", (-43, 52)), "buck": ("降圧（右の側壁）", (40, 52))}
for name, (lab, (tx, tz)) in wall_items.items():
    lo, hi = bbox(by[name])
    col = LABELS[name][1]
    ax2.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fill=False, ec=col, lw=1.6, ls="--", hatch="//"))
    ax2.annotate(lab, xy=((lo[0] + hi[0]) / 2, hi[2]), xytext=(tx, tz), ha="center", fontsize=8.5,
                 arrowprops=dict(arrowstyle="->", color=col))
ax2.axhline(0, color="#c33", lw=0.8, ls="--")
ax2.text(nose + 1, -1.5, "z=0\n（外転軸）", color="#c33", fontsize=7, va="top")
ax2.set_xlim(-nose - 8, nose + 22)
ax2.set_ylim(p.floor_z - 16, p.top_z + 26)
ax2.set_aspect("equal")
ax2.set_title(f"横から（胴体の高さ {p.top_z - p.floor_z:.0f} mm。斜線＝側壁に付く部品）", fontsize=11)
ax2.set_xlabel("x 前 [mm]"); ax2.set_ylabel("z 上 [mm]")
ax2.grid(alpha=0.25)
fig.suptitle("胴体の中の部品配置（寸法はモデルから自動で取得）", fontsize=13)
fig.tight_layout()
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "out" / "img" / "layout_body.png"
fig.savefig(out, dpi=110)
print(out)
