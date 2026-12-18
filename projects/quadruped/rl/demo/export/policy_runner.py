"""学習した方策を numpy だけで動かす（ラズパイ用。torch も Stable-Baselines3 もいりません）。

export_policy.py が書き出す policy.npz（重み）と policy.json（関節の順番・立ち姿勢・倍率など）を読みます。

  ctrl = PolicyController("export/policy.npz")
  ctrl.reset()
  while True:                                   # 50 Hz（policy.json の control_dt）
      gyro = imu の角速度 [rad/s]（胴体の向きの x 前・y 左・z 上）
      quat = imu の姿勢の四元数 (w, x, y, z)（BNO085 なら Game Rotation Vector。向き yaw は使わない）
      q, qd = 12 関節の角度 [rad] と角速度 [rad/s]（URDF の向きと 0 点に直したもの。順番は ctrl.joints）
      q_target = ctrl.step(gyro, quat, q, qd, cmd=(vx, vy, wz))
      サーボへ q_target を送る

観測の並びと倍率は学習の環境（quadruped_env.py の _obs）と同じです。歩調の時計（位相）は PolicyController が
step のたびに進めます。決まった周期（policy.json の control_dt）で呼んでください。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _act(x, name):
    if name == "elu":
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    if name == "tanh":
        return np.tanh(x)
    if name == "relu":
        return np.maximum(x, 0)
    raise ValueError(name)


class MLPPolicy:
    """観測 → 行動（−1〜1）。重みは policy.npz（w0, b0, w1, b1, …）。"""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        n = len([k for k in z.files if k.startswith("w")])
        self.W = [z[f"w{i}"].astype(np.float32) for i in range(n)]
        self.b = [z[f"b{i}"].astype(np.float32) for i in range(n)]
        self.activation = str(z["activation"]) if "activation" in z.files else "elu"

    def act(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W.T + b
            if i < len(self.W) - 1:
                x = _act(x, self.activation)
        return np.clip(x, -1.0, 1.0)


def gravity_in_body(quat_wxyz):
    """姿勢の四元数（世界 ← 胴体）から、胴体の向きで見た重力の向き（長さ 1）を求める。水平なら (0, 0, −1)。"""
    w, x, y, z = np.asarray(quat_wxyz, dtype=float) / np.linalg.norm(quat_wxyz)
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class PolicyController:
    """センサの値から観測を作り、方策を通して 12 関節の目標角を返す。"""

    def __init__(self, npz_path, meta_path=None):
        npz_path = Path(npz_path)
        meta_path = Path(meta_path) if meta_path else npz_path.with_suffix(".json")
        self.meta = m = json.loads(meta_path.read_text(encoding="utf-8"))
        self.policy = MLPPolicy(npz_path)
        self.joints = m["joints"]
        self.q_home = np.array(m["q_home"])
        self.action_scale = np.array(m["action_scale"])
        self.q_lo, self.q_hi = np.array(m["q_lower"]), np.array(m["q_upper"])
        sc = m["obs_scales"]
        self.s_gyro, self.s_cmd, self.s_qd = sc["gyro"], np.array(sc["command"]), sc["joint_vel"]
        self.control_dt = m["control_dt"]
        self.gait_freq = m.get("gait_freq", 0.0)
        self.reset()

    def reset(self, phase: float = 0.0):
        self.last_action = np.zeros(12)
        self.phase = phase

    def observation(self, gyro, quat_wxyz, q, qd, cmd):
        clock = [np.sin(2 * np.pi * self.phase), np.cos(2 * np.pi * self.phase)] if self.gait_freq > 0 else [0.0, 0.0]
        return np.concatenate([np.asarray(gyro, float) * self.s_gyro, gravity_in_body(quat_wxyz),
                               np.asarray(cmd, float) * self.s_cmd, np.asarray(q, float) - self.q_home,
                               np.asarray(qd, float) * self.s_qd, self.last_action, clock]).astype(np.float32)

    def step(self, gyro, quat_wxyz, q, qd, cmd=(0.0, 0.0, 0.0)):
        obs = self.observation(gyro, quat_wxyz, q, qd, cmd)
        a = self.policy.act(obs).astype(float)
        self.last_action = a
        self.phase = (self.phase + self.gait_freq * self.control_dt) % 1.0
        return np.clip(self.q_home + a * self.action_scale, self.q_lo, self.q_hi)
