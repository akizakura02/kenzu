"""学習した方策を動かして、指令への追従をグラフと動画で確かめる。

  python play.py runs/xxx/model.zip                    # 止まる → 前進 → 速く → 曲がる …の決まった流れ
  python play.py runs/xxx                              # フォルダなら model.zip（なければ最新の途中保存）
  python play.py --latest --video play.mp4             # runs/ の一番新しい方策。動画も作る（ffmpeg が必要）
  python play.py runs/xxx --cmd 0.3 0 0 --seconds 10   # 一定の指令
  python play.py runs/xxx --randomize                  # 学習と同じ乱数化（摩擦・重さ・押し・遅れ）で
  python play.py runs/xxx --randomize --episodes 20    # 20 回くり返して、転倒の数と追従の誤差をまとめる
  python play.py runs/xxx --viewer                     # MuJoCo のビューアで操縦（↑↓ 前後、←→ 旋回、
                                                       #   PageUp/PageDown 横、Home 止まる）。macOS は mjpython で
  python play.py export/policy.npz                     # 書き出した方策（numpy 版）でも動かせる

出力（方策のフォルダ）: play.png（指令と実際の速度・高さ・傾き・足の接地・トルク）、play.csv、play.txt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path

# 画面のない Linux（サーバ・クラウド）では、動画の描画に EGL を使う
if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from quadruped_env import LEGS, EnvConfig, QuadrupedEnv

HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------
# 方策と設定の読み込み
def find_model(path: str | None, latest: bool) -> Path:
    if latest or path is None:
        cands = sorted((HERE / "runs").glob("*/model.zip")) + sorted((HERE / "runs").glob("*/checkpoints/*.zip"))
        if not cands:
            sys.exit("runs/ に方策がありません。先に train.py で学習してください")
        return max(cands, key=lambda p: p.stat().st_mtime)
    p = Path(path)
    if p.is_dir():
        if (p / "model.zip").exists():
            return p / "model.zip"
        ck = sorted((p / "checkpoints").glob("*.zip"), key=lambda q: q.stat().st_mtime)
        if not ck:
            sys.exit(f"{p} に model.zip も途中保存もありません")
        return ck[-1]
    if not p.exists():
        sys.exit(f"{p} がありません")
    return p


def load_policy(model_path: Path, stochastic: bool = False):
    """観測（47 個）→ 行動（12 個、−1〜1）の関数と、学習時の設定（あれば）を返す。"""
    if model_path.suffix == ".npz":
        from policy_runner import MLPPolicy
        pol = MLPPolicy(model_path)
        meta = model_path.with_suffix(".json")
        env_cfg = json.loads(meta.read_text(encoding="utf-8"))["env"] if meta.exists() else None
        return pol.act, env_cfg, model_path.parent
    from stable_baselines3 import PPO
    model = PPO.load(model_path, device="cpu")
    run = model_path.parent.parent if model_path.parent.name == "checkpoints" else model_path.parent
    cfgp = run / "config.json"
    env_cfg = json.loads(cfgp.read_text(encoding="utf-8"))["env"] if cfgp.exists() else None
    return (lambda obs: model.predict(obs, deterministic=not stochastic)[0]), env_cfg, run


def make_config(env_cfg: dict | None, randomize: bool) -> EnvConfig:
    cfg = EnvConfig()
    if env_cfg:
        names = {f.name for f in fields(EnvConfig)}
        for k, v in env_cfg.items():
            if k == "model_path" and not (v and Path(v).exists()):
                continue                                     # 学習したときのモデルが見つからなければ既定のモデル
            if k in names:
                setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
    if not randomize:
        cfg.randomize = False
        cfg.obs_noise = False
        cfg.init_q_noise = 0.0
    return cfg


def schedule_for(cfg: EnvConfig):
    """学習した指令の範囲に合わせた、確かめるための指令の流れ（名前, 秒, (vx, vy, wz)）。"""
    vx_lo, vx_hi = cfg.cmd_vx
    vy = max(abs(v) for v in cfg.cmd_vy)
    wz = max(abs(v) for v in cfg.cmd_wz)
    fast, mid = round(0.9 * vx_hi, 2), round(0.55 * vx_hi, 2)
    seg = [("止まる", 2.0, (0.0, 0.0, 0.0)), ("前進", 4.0, (mid, 0.0, 0.0)), ("前進（速く）", 4.0, (fast, 0.0, 0.0))]
    if wz > 0.05:
        seg += [("左へ曲がる", 4.0, (mid, 0.0, round(0.8 * wz, 2))), ("右へ曲がる", 4.0, (mid, 0.0, -round(0.8 * wz, 2)))]
    if vy > 0.02:
        seg += [("左へ横歩き", 4.0, (0.0, round(0.8 * vy, 2), 0.0)), ("右へ横歩き", 4.0, (0.0, -round(0.8 * vy, 2), 0.0))]
    if vx_lo < -0.05:
        seg += [("後ろへ", 4.0, (round(0.8 * vx_lo, 2), 0.0, 0.0))]
    if wz > 0.5:
        seg += [("その場で旋回", 4.0, (0.0, 0.0, round(0.8 * wz, 2)))]
    seg += [("止まる", 3.0, (0.0, 0.0, 0.0))]
    return seg


# ----------------------------------------------------------------------
def roll_pitch(env: QuadrupedEnv):
    R = env.data.xmat[env.base_body].reshape(3, 3)
    return math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))


def find_font():
    try:
        from matplotlib import font_manager
        for fam in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Hiragino Sans", "Yu Gothic", "Meiryo"):
            try:
                return fam, font_manager.findfont(fam, fallback_to_default=False)
            except Exception:
                continue
    except ImportError:
        pass
    return None, None


class VideoWriter:
    """ffmpeg にフレームを流して mp4 を作る。速度と指令を左上に書く。"""

    def __init__(self, path: Path, size_hw, fps: int):
        h, w = size_hw
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                                   "-crf", "23", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        from PIL import ImageFont
        _, fpath = find_font()
        try:
            self.font = ImageFont.truetype(fpath, 18) if fpath else ImageFont.load_default()
        except Exception:
            self.font = ImageFont.load_default()

    def add(self, frame: np.ndarray, lines: list[str]):
        from PIL import Image, ImageDraw
        img = Image.fromarray(frame)
        dr = ImageDraw.Draw(img, "RGBA")
        wmax = max(dr.textbbox((0, 0), s, font=self.font)[2] for s in lines)
        dr.rectangle([8, 8, 24 + wmax, 14 + 24 * len(lines)], fill=(255, 255, 255, 200))
        for i, s in enumerate(lines):
            dr.text((16, 12 + 24 * i), s, fill=(25, 25, 25), font=self.font)
        self.p.stdin.write(np.asarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


# ----------------------------------------------------------------------
def run_episode(env: QuadrupedEnv, policy, schedule, seed: int, video: VideoWriter | None = None, video_every: int = 2):
    obs, _ = env.reset(seed=seed)
    log, t, k = [], 0.0, 0
    fell = None
    for name, secs, cmd in schedule:
        env.set_command(*cmd)
        obs = env._obs()                                     # 指令を変えたので観測を取り直す
        for _ in range(int(round(secs / env.dt))):
            act = np.asarray(policy(obs), dtype=float)
            obs, r, term, trunc, info = env.step(act)
            d = env.data
            feet = env._contacts()[0]
            qd = d.qvel[env.vadr]
            tau = d.actuator_force[env.aid] - env.bemf * qd
            roll, pitch = roll_pitch(env)
            t = k * env.dt
            log.append(dict(t=t, seg=name, cmd_vx=cmd[0], cmd_vy=cmd[1], cmd_wz=cmd[2],
                            vx=info["base_vel"][0], vy=info["base_vel"][1], wz=info["yaw_rate"],
                            height=float(d.qpos[2]), roll=roll, pitch=pitch, reward=r,
                            **{f"contact_{leg}": int(feet[i]) for i, leg in enumerate(LEGS)},
                            **{f"tau_{j}": float(np.abs(tau[i::3]).max()) for i, j in enumerate(("hip", "thigh", "calf"))},
                            **{f"act_{i}": float(act[i]) for i in range(12)}))
            if video is not None and k % video_every == 0:
                video.add(env.render(), [f"{name}", f"指令 前後 {cmd[0]:+.2f} m/s  横 {cmd[1]:+.2f}  旋回 {cmd[2]:+.2f} rad/s",
                                         f"実際 前後 {info['base_vel'][0]:+.2f} m/s  横 {info['base_vel'][1]:+.2f}  "
                                         f"旋回 {info['yaw_rate']:+.2f} rad/s", f"{t:5.1f} s"])
            k += 1
            if term:
                fell = t
                break
        if fell is not None:
            break
    return log, fell


def summarize(log, fell, cfg: EnvConfig):
    import pandas as pd
    df = pd.DataFrame(log)
    rows = []
    for (i, name), g in df.groupby([(df.seg != df.seg.shift()).cumsum(), "seg"], sort=False):
        g = g[g.t >= g.t.iloc[0] + 1.0]                      # 指令を変えてから 1 秒は除く
        if len(g) == 0:
            continue
        duty = g[[f"contact_{leg}" for leg in LEGS]].mean().mean()
        rows.append(dict(区間=name, 指令_前後=g.cmd_vx.iloc[0], 実際_前後=g.vx.mean(), 指令_横=g.cmd_vy.iloc[0],
                         実際_横=g.vy.mean(), 指令_旋回=g.cmd_wz.iloc[0], 実際_旋回=g.wz.mean(),
                         高さ_mm=g.height.mean() * 1000, 傾き最大_deg=max(g.roll.abs().max(), g.pitch.abs().max()),
                         接地率=duty))
    tab = pd.DataFrame(rows)
    lines = ["区間ごとの平均（指令を変えてから 1 秒後から）:", tab.to_string(index=False, float_format=lambda v: f"{v:.3f}")]
    lines.append(f"転倒: {'なし' if fell is None else f'{fell:.1f} 秒で転倒'}")
    lines.append("関節トルクの最大（4 脚の中で） N·m: " + ", ".join(f"{j} {df[f'tau_{j}'].max():.2f}" for j in ("hip", "thigh", "calf")))
    sat = (df[[f"act_{i}" for i in range(12)]].abs() > 0.98).mean().mean()
    lines.append(f"行動が範囲の端（±1）に張り付いていた割合: {sat * 100:.1f}%")
    return df, tab, "\n".join(lines)


def plot(df, path: Path, title: str, cfg: EnvConfig, stall: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam, _ = find_font()
    if fam:
        plt.rcParams["font.family"] = fam
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                         "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    BLUE, ORANGE, AQUA, CMD = "#257de0", "#f47230", "#00b894", "#191919"
    t = df.t.values
    win = max(1, int(round(0.5 / cfg.control_dt)))
    smooth = lambda x: np.convolve(x, np.ones(win) / win, mode="same")  # noqa: E731
    fig, axs = plt.subplots(6, 1, figsize=(11, 13.5), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1, 1, 1, 0.8, 1]))
    for ax, key, cmdkey, lab in ((axs[0], "vx", "cmd_vx", "前後の速度 m/s"), (axs[1], "vy", "cmd_vy", "横の速度 m/s"),
                                 (axs[2], "wz", "cmd_wz", "旋回の速さ rad/s")):
        ax.plot(t, df[key], color=BLUE, lw=0.6, alpha=0.35)
        ax.plot(t, smooth(df[key].values), color=BLUE, lw=2, label="実際（0.5 秒の平均）")
        ax.plot(t, df[cmdkey], color=CMD, lw=1.5, ls="--", label="指令")
        ax.set_ylabel(lab)
        ax.legend(loc="upper right", frameon=False, ncol=2)
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=12, fontweight="bold")
    # 区間の名前
    starts = df.index[df.seg != df.seg.shift()]
    for i in starts:
        for ax in axs:
            ax.axvline(t[i], color="#cccccc", lw=0.8, zorder=0)
        axs[0].text(t[i] + 0.1, 1.01, df.seg[i], transform=axs[0].get_xaxis_transform(), va="bottom", fontsize=9,
                    color="#666666", clip_on=False)
    axs[3].plot(t, df.height * 1000, color=BLUE, lw=1.5)
    axs[3].axhline(cfg.base_height_target * 1000, color=CMD, lw=1, ls="--")
    axs[3].text(t[-1], cfg.base_height_target * 1000, f"目標 {cfg.base_height_target * 1000:.0f} mm", va="bottom",
                ha="right", fontsize=9, color="#666666", bbox=dict(fc="white", ec="none", pad=1))
    axs[3].set_ylabel("胴体の高さ mm")
    # 足の接地（ガイト図）
    for i, leg in enumerate(LEGS):
        c = df[f"contact_{leg}"].values.astype(bool)
        edges = np.flatnonzero(np.diff(np.r_[0, c.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            axs[4].broken_barh([(t[s], t[min(e, len(t) - 1)] - t[s] + cfg.control_dt)], (3 - i - 0.35, 0.7), color=BLUE)
    axs[4].set_yticks([3, 2, 1, 0], [f"{leg} 接地" for leg in LEGS])
    axs[4].set_ylim(-0.6, 3.6)
    axs[4].spines["left"].set_visible(False)
    for (j, col) in (("hip", BLUE), ("thigh", ORANGE), ("calf", AQUA)):
        axs[5].plot(t, df[f"tau_{j}"], color=col, lw=1, label=j)
    axs[5].axhline(stall, color=CMD, lw=1, ls="--")
    axs[5].text(t[-1], stall, f"最大トルク {stall:.2f} N·m", va="bottom", ha="right", fontsize=9, color="#666666")
    axs[5].set_ylabel("関節トルク N·m\n（4 脚の最大）")
    axs[5].legend(loc="upper left", frameon=False, ncol=3)
    axs[5].set_xlabel("時間 s")
    for ax in axs:
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------
def run_viewer(env: QuadrupedEnv, policy, cfg: EnvConfig):
    """MuJoCo のビューアで、キーボードから速度を指令して歩かせる。"""
    import mujoco.viewer
    cmd = np.zeros(3)
    lim = np.array([max(abs(v) for v in cfg.cmd_vx), max(abs(v) for v in cfg.cmd_vy), max(abs(v) for v in cfg.cmd_wz)])
    keys = {265: (0, 0.05), 264: (0, -0.05), 263: (2, 0.2), 262: (2, -0.2), 266: (1, 0.05), 267: (1, -0.05)}

    def on_key(code):
        if code in keys:
            i, dv = keys[code]
            cmd[i] = float(np.clip(cmd[i] + dv, -lim[i], lim[i]))
        elif code == 268:                                    # Home
            cmd[:] = 0.0
        else:
            return
        print(f"指令: 前後 {cmd[0]:+.2f} m/s  横 {cmd[1]:+.2f} m/s  旋回 {cmd[2]:+.2f} rad/s")

    obs, _ = env.reset(seed=0)
    env.max_steps = 10 ** 9                                  # 時間切れでやり直さない
    print("↑↓: 前後、←→: 旋回、PageUp/PageDown: 横、Home: 止まる。ウィンドウを閉じると終わります")
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as v:
        while v.is_running():
            t0 = time.time()
            with v.lock():
                env.set_command(*cmd)
                obs = env._obs()
                obs, r, term, trunc, info = env.step(np.asarray(policy(obs), dtype=float))
                if term or trunc:
                    print("転倒したのでやり直します" if term else "時間切れなのでやり直します")
                    obs, _ = env.reset()
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


def evaluate(env, policy, schedule, episodes: int, seed: int, randomize: bool):
    """何回もくり返して、転倒の数と、指令への追従の誤差（指令を変えてから 1 秒後から）をまとめる。"""
    import pandas as pd
    falls, rows = 0, []
    for e in range(episodes):
        log, fell = run_episode(env, policy, schedule, seed + e)
        falls += fell is not None
        df = pd.DataFrame(log)
        sid = (df.seg != df.seg.shift()).cumsum()
        g = df[df.t >= df.groupby(sid).t.transform("first") + 1.0]
        seg = g.groupby(sid[g.index]).agg(vx=("vx", "mean"), vy=("vy", "mean"), wz=("wz", "mean"), cvx=("cmd_vx", "first"),
                                          cvy=("cmd_vy", "first"), cwz=("cmd_wz", "first"))
        mv = (seg.cvx.abs() + seg.cvy.abs() + seg.cwz.abs()) > 0
        rows.append({"前後の速さの誤差": (seg.vx - seg.cvx)[mv].abs().mean(), "横の速さの誤差": (seg.vy - seg.cvy)[mv].abs().mean(),
                     "旋回の速さの誤差": (seg.wz - seg.cwz)[mv].abs().mean(),
                     "止まる指令での速さ": np.hypot(seg.vx, seg.vy)[~mv].mean() if (~mv).any() else np.nan})
    tab = pd.DataFrame(rows)
    print(f"{episodes} 回（{'乱数化あり' if randomize else '乱数化なし'}）: 転倒 {falls} 回")
    print("区間ごとの平均の速さと指令の差（指令を変えてから 1 秒後から。m/s・rad/s）の平均:")
    print(tab.mean().to_string(float_format=lambda v: f"{v:.3f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", help="model.zip・runs/ のフォルダ・書き出した policy.npz")
    ap.add_argument("--latest", action="store_true", help="runs/ の一番新しい方策を使う")
    ap.add_argument("--cmd", type=float, nargs=3, metavar=("VX", "VY", "WZ"), help="一定の指令（m/s, m/s, rad/s）")
    ap.add_argument("--seconds", type=float, default=10.0, help="--cmd のときの長さ")
    ap.add_argument("--randomize", action="store_true", help="学習と同じ乱数化を入れる（既定は名目の値）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None, help="動画の出力先（.mp4）")
    ap.add_argument("--out", default=None, help="グラフなどの出力先フォルダ（既定は方策のフォルダ）")
    ap.add_argument("--viewer", action="store_true", help="MuJoCo のビューアで操縦する")
    ap.add_argument("--stochastic", action="store_true", help="学習中と同じく行動にばらつきを入れる（既定は平均の行動）")
    ap.add_argument("--episodes", type=int, default=1, help="くり返す回数（2 以上なら結果をまとめるだけ。グラフ・動画なし）")
    a = ap.parse_args()

    model_path = find_model(a.model, a.latest)
    policy, env_cfg, run = load_policy(model_path, a.stochastic)
    cfg = make_config(env_cfg, a.randomize)
    env = QuadrupedEnv(cfg)
    print(f"方策: {model_path}")
    if a.viewer:
        run_viewer(env, policy, cfg)
        return
    schedule = [("一定の指令", a.seconds, tuple(a.cmd))] if a.cmd else schedule_for(cfg)
    if a.episodes > 1:
        evaluate(env, policy, schedule, a.episodes, a.seed, a.randomize)
        return
    video = VideoWriter(Path(a.video), cfg.render_size, int(round(1 / (cfg.control_dt * 2)))) if a.video else None
    log, fell = run_episode(env, policy, schedule, a.seed, video)
    if video:
        video.close()
        print(f"動画: {a.video}")
    out = Path(a.out) if a.out else run
    out.mkdir(parents=True, exist_ok=True)
    df, tab, text = summarize(log, fell, cfg)
    print(text)
    df.to_csv(out / "play.csv", index=False)
    (out / "play.txt").write_text(f"方策: {model_path}\n" + text + "\n", encoding="utf-8")
    stall = float(env.nom["force"][env.aid[0], 1])
    try:
        name = model_path.resolve().relative_to(HERE / "runs")
    except ValueError:
        name = model_path.name
    title = f"指令への追従（{name}、{'乱数化あり' if a.randomize else '乱数化なし'}）"
    plot(df, out / "play.png", title, cfg, stall)
    print(f"グラフ: {out / 'play.png'}")


if __name__ == "__main__":
    main()
