"""学習の記録（progress.csv）をグラフにする。

  python plot_progress.py runs/xxx            # → runs/xxx/progress.png
  python plot_progress.py runs/a runs/b       # 2 つ以上の学習を重ねて比べる（→ 最初のフォルダ）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from play import find_font

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
POSITIVE = ("tracking_lin_vel", "tracking_ang_vel", "gait_contact", "feet_air_time")
LABELS = {"tracking_lin_vel": "速度の追従（前後・横）", "tracking_ang_vel": "旋回の追従", "gait_contact": "時計どおりの接地",
          "feet_air_time": "足を上げる", "penalty": "罰の合計（姿勢・力・ばたつき・転倒など）"}


def load(run: Path):
    df = pd.read_csv(run / "progress.csv")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8")) if (run / "config.json").exists() else {}
    dt = cfg.get("env", {}).get("control_dt", 0.02)
    df["msteps"] = df["time/total_timesteps"] / 1e6
    df["ep_seconds"] = df["rollout/ep_len_mean"] * dt
    terms = [c for c in df.columns if c.startswith("terms/")]
    pen = [c for c in terms if c.split("/", 1)[1] not in POSITIVE]
    df["terms/penalty"] = df[pen].sum(axis=1) if pen else np.nan
    return df


def smooth(y, n=5):
    y = np.asarray(y, float)
    if len(y) < n:
        return y
    k = np.ones(n) / n
    pad = np.r_[np.full(n // 2, y[0]), y, np.full(n - 1 - n // 2, y[-1])]
    return np.convolve(pad, k, mode="valid")


def plot(runs: list[Path], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam, _ = find_font()
    if fam:
        plt.rcParams["font.family"] = fam
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    dfs = {r.name: load(r) for r in runs}
    fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    panels = [(axs[0, 0], "rollout/ep_rew_mean", "1 エピソード（20 秒）の報酬の合計"),
              (axs[0, 1], "episode/vel_err_mps", "指令と実際の速度の差 m/s（小さいほどよい）"),
              (axs[1, 0], "ep_seconds", "エピソードの長さ s（20 秒 = 転ばずに最後まで）")]
    for ax, key, title in panels:
        for i, (name, df) in enumerate(dfs.items()):
            if key not in df:
                continue
            col = SERIES[i % len(SERIES)]
            ax.plot(df.msteps, df[key], color=col, lw=0.8, alpha=0.3)
            ax.plot(df.msteps, smooth(df[key]), color=col, lw=2, label=name)
        ax.set_title(title)
        if key == "ep_seconds":
            ax.set_ylim(0, 21)
        if len(dfs) > 1:
            ax.legend(frameon=False)
    # 報酬の内訳（最初の学習）
    ax = axs[1, 1]
    df = next(iter(dfs.values()))
    keys = [k for k in (*POSITIVE, "penalty") if f"terms/{k}" in df]
    for i, k in enumerate(keys):
        ax.plot(df.msteps, smooth(df[f"terms/{k}"]), color=SERIES[i], lw=2, label=LABELS.get(k, k))
    ax.axhline(0, color="#9c9c9c", lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.6)                    # 凡例の場所をあける
    ax.set_title("報酬の内訳（1 エピソードあたり）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for a in axs.ravel():
        a.grid(axis="y", color="#e6e6e6", lw=0.8)
        a.set_axisbelow(True)
    for a in axs[1]:
        a.set_xlabel("学習した歩数（百万）")
    fig.suptitle(f"学習の経過（{', '.join(dfs)}）", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    out = Path(a.out) if a.out else runs[0] / "progress.png"
    print(plot(runs, out))


if __name__ == "__main__":
    main()
