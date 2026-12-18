"""PPO（Stable-Baselines3）で歩き方を学習する。

  python train.py                              # 全方向の指令（前後・左右・旋回）。CPU の数だけ環境を並列に
  python train.py --task forward --steps 6e6   # まず前進だけ（短時間で歩き始める）
  python train.py --resume runs/xxx/model.zip  # 続きから

出力（runs/<日時>_<task>/）:
  model.zip              学習した方策（play.py・export_onnx.py で使う）
  checkpoints/           途中の方策
  progress.csv           学習の記録（報酬・報酬の内訳・前進速度など）。progress.png はそのグラフ
  config.json            環境と学習の設定
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from quadruped_env import EnvConfig, QuadrupedEnv
from vec_env import MultiDummyVecEnv

HERE = Path(__file__).resolve().parent

TASKS = {
    # 全方向（前後 −0.2〜0.4 m/s、左右 ±0.15 m/s、旋回 ±0.8 rad/s）
    "walk": dict(),
    # 前進だけ（0.1〜0.35 m/s、旋回は小さく）。まず歩けるようになるかを見るとき
    "forward": dict(cmd_vx=(0.10, 0.35), cmd_vy=(0.0, 0.0), cmd_wz=(-0.3, 0.3)),
}


def make_env(cfg: EnvConfig, seed: int):
    def _f():
        env = QuadrupedEnv(cfg)
        env.reset(seed=seed)
        return env
    return _f


class TermLogger(BaseCallback):
    """エピソードの報酬の内訳と、指令への追従を記録する。"""

    def __init__(self):
        super().__init__()
        self.buf = {}
        self.vel_err = []

    def _on_step(self):
        for info in self.locals["infos"]:
            if "cmd" in info:
                self.vel_err.append(float(np.linalg.norm(info["cmd"][:2] - info["base_vel"][:2])))
            if "episode_terms" in info:
                for k, v in info["episode_terms"].items():
                    self.buf.setdefault(k, []).append(v)
                self.buf.setdefault("_seconds", []).append(info["episode_seconds"])
        return True

    def _on_rollout_end(self):
        for k, v in self.buf.items():
            if v:
                name = "episode/seconds" if k == "_seconds" else f"terms/{k}"
                self.logger.record(name, float(np.mean(v)))
        if self.vel_err:
            self.logger.record("episode/vel_err_mps", float(np.mean(self.vel_err)))
        self.buf, self.vel_err = {}, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="walk", choices=list(TASKS))
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--envs", type=int, default=0, help="環境の数（0 = CPU の数 × 8）")
    ap.add_argument("--procs", type=int, default=0, help="環境を動かすプロセスの数（0 = CPU の数）")
    ap.add_argument("--n-steps", type=int, default=0, help="1 環境が 1 回の更新までに集める歩数（0 = 自動）")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="cpu / cuda（MLP が小さいので cpu で十分なことが多い）")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-randomize", action="store_true", help="乱数化（摩擦・重さ・押し・遅れなど）を切る")
    ap.add_argument("--save-every", type=float, default=1e6, help="途中の方策を保存する間隔（歩）")
    ap.add_argument("--scene", default=None, help="使うモデル（scene.xml）。既定は ../out/urdf/ か model/")
    a = ap.parse_args()

    torch.set_num_threads(1)
    n_cpu = os.cpu_count() or 2
    n_envs = a.envs or n_cpu * 8
    n_procs = a.procs or n_cpu
    n_steps = a.n_steps or max(128, 16384 // n_envs)      # 1 回の更新で約 16k 歩
    cfg = EnvConfig(**TASKS[a.task])
    if a.scene:
        cfg.model_path = str(Path(a.scene).resolve())
    if a.no_randomize:
        cfg.randomize = False
        cfg.obs_noise = False
    run = Path(a.out) if a.out else HERE / "runs" / (time.strftime("%Y%m%d_%H%M%S") + f"_{a.task}")
    run.mkdir(parents=True, exist_ok=True)
    fns = [make_env(cfg, a.seed * 1000 + i) for i in range(n_envs)]
    venv = MultiDummyVecEnv(fns, n_procs) if n_procs > 1 else DummyVecEnv(fns)
    venv = VecMonitor(venv)
    batch = n_envs * n_steps
    hp = dict(n_steps=n_steps, batch_size=min(4096, batch), n_epochs=5, learning_rate=a.lr, gamma=0.99,
              gae_lambda=0.95, clip_range=0.2, ent_coef=0.003, vf_coef=1.0, max_grad_norm=1.0, target_kl=0.03,
              policy_kwargs=dict(net_arch=dict(pi=[256, 128, 64], vf=[256, 128, 64]), activation_fn=torch.nn.ELU,
                                 log_std_init=-1.0))
    if a.resume:
        model = PPO.load(a.resume, env=venv, device=a.device)
    else:
        model = PPO("MlpPolicy", venv, seed=a.seed, device=a.device, verbose=0, **hp)
    model.set_logger(configure(str(run), ["stdout", "csv"]))
    info = {"task": a.task, "env": asdict(cfg), "ppo": {k: (str(v) if k == "policy_kwargs" else v) for k, v in hp.items()},
            "n_envs": n_envs, "n_procs": n_procs, "steps": a.steps}
    (run / "config.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    ckpt = CheckpointCallback(save_freq=max(1, int(a.save_every // n_envs)), save_path=str(run / "checkpoints"), name_prefix="ppo")
    t0 = time.time()
    model.learn(total_timesteps=int(a.steps), callback=[ckpt, TermLogger()], reset_num_timesteps=not a.resume,
                progress_bar=False)
    model.save(run / "model.zip")
    print(f"学習完了: {int(a.steps):,} 歩、{(time.time() - t0) / 60:.1f} 分 → {run / 'model.zip'}")
    venv.close()
    try:
        from plot_progress import plot
        print(f"学習の経過: {plot([run], run / 'progress.png')}")
    except Exception as e:                                   # グラフが作れなくても学習の結果は残す
        print(f"学習の経過のグラフは作れませんでした: {e}")


if __name__ == "__main__":
    main()
