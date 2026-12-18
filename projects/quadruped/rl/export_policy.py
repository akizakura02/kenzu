"""学習した方策を、ラズパイで動かせる形に書き出す。

  python export_policy.py runs/xxx              # → runs/xxx/export/
  python export_policy.py --latest

出力（export/）:
  policy.npz        重み。numpy だけで動かせる（policy_runner.py の PolicyController で読む）
  policy.onnx       同じ方策の ONNX 版（onnxruntime などで使うとき。torch の ONNX 書き出しが使えれば）
  policy.json       関節の順番・立ち姿勢・行動の倍率・可動範囲・観測の倍率・制御周期・サーボの値・学習時の環境の設定
  policy_runner.py  実機側で使う numpy 版の実行部（コピー）

書き出したあとに次を確かめて export/check.txt に書く:
  1. SB3・numpy・ONNX の 3 つで、同じ観測から同じ行動が出るか
  2. 実機と同じ形の入力（IMU の四元数と角速度・関節の角度と角速度）から PolicyController で観測を作り、
     環境の観測と一致するか。そのままシミュレーションを歩かせて、SB3 で歩かせたときと速さが合うか
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from play import find_model, make_config, schedule_for
from policy_runner import MLPPolicy, PolicyController
from quadruped_env import JOINTS, QuadrupedEnv

HERE = Path(__file__).resolve().parent


def actor_layers(policy):
    """SB3 の方策から、行動を出す部分（全結合の層と活性化関数）を取り出す。"""
    layers, act = [], None
    for mod in policy.mlp_extractor.policy_net:
        if isinstance(mod, torch.nn.Linear):
            layers.append(mod)
        else:
            act = type(mod).__name__.lower()
    layers.append(policy.action_net)
    return layers, act or "elu"


class Actor(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.net = policy.mlp_extractor.policy_net
        self.out = policy.action_net

    def forward(self, obs):
        return torch.clamp(self.out(self.net(obs)), -1.0, 1.0)


def export_onnx(policy, path: Path):
    actor = Actor(policy).eval()
    dummy = torch.zeros(1, 47)
    kw = dict(input_names=["obs"], output_names=["action"], dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
              opset_version=17)
    errors = []
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    for extra in (dict(dynamo=False), dict()):
        try:
            torch.onnx.export(actor, (dummy,), str(path), **kw, **extra)
            return None
        except Exception as e:  # 古い torch には dynamo 引数がない・新しい書き出しには onnxscript が要る など
            errors.append(f"{type(e).__name__}: {e}")
    return " / ".join(errors)


def rollout(env, act_fn, schedule, seed):
    """SB3（または numpy）方策で環境を歩かせ、観測と前後の速度を記録する。"""
    obs, _ = env.reset(seed=seed)
    obs_log, vx = [], []
    for _, secs, cmd in schedule:
        env.set_command(*cmd)
        obs = env._obs()
        for _ in range(int(round(secs / env.dt))):
            obs_log.append(obs)
            obs, _, term, _, info = env.step(act_fn(obs))
            vx.append(info["base_vel"][0])
            if term:
                return np.array(obs_log), np.array(vx), True
    return np.array(obs_log), np.array(vx), False


def rollout_runner(env, ctrl: PolicyController, schedule, seed):
    """実機と同じ形の入力から PolicyController で目標角を作り、物理だけを進める。"""
    m, d = env.model, env.data
    env.reset(seed=seed)
    ctrl.reset(phase=env.phase)
    quat_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")]
    gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
    vx, obs_err = [], 0.0
    for _, secs, cmd in schedule:
        env.set_command(*cmd)
        for _ in range(int(round(secs / env.dt))):
            gyro = d.sensordata[gyro_adr:gyro_adr + 3].copy()
            quat = d.sensordata[quat_adr:quat_adr + 4].copy()
            q, qd = d.qpos[env.qadr].copy(), d.qvel[env.vadr].copy()
            ob = ctrl.observation(gyro, quat, q, qd, cmd)
            env.last_action, env.phase = ctrl.last_action, ctrl.phase   # 環境の観測と比べるため
            obs_err = max(obs_err, float(np.abs(ob - env._obs()).max()))
            d.ctrl[env.aid] = ctrl.step(gyro, quat, q, qd, cmd)
            mujoco.mj_step(m, d, nstep=env.n_sub)
            R = d.xmat[env.base_body].reshape(3, 3)
            vx.append(float((R.T @ d.qvel[0:3])[0]))
            if d.qpos[2] < env.cfg.min_height:
                return np.array(vx), obs_err, True
    return np.array(vx), obs_err, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", help="model.zip か runs/ のフォルダ")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--out", default=None, help="出力先（既定は 方策のフォルダ/export）")
    a = ap.parse_args()

    from stable_baselines3 import PPO
    model_path = find_model(a.model, a.latest)
    model = PPO.load(model_path, device="cpu")
    run = model_path.parent.parent if model_path.parent.name == "checkpoints" else model_path.parent
    out = Path(a.out) if a.out else run / "export"
    out.mkdir(parents=True, exist_ok=True)
    cfgp = run / "config.json"
    run_cfg = json.loads(cfgp.read_text(encoding="utf-8")) if cfgp.exists() else {}
    cfg = make_config(run_cfg.get("env"), randomize=False)
    env = QuadrupedEnv(cfg)
    env.reset(seed=0)

    # 1) 重み → npz
    layers, act = actor_layers(model.policy)
    arrays = {}
    for i, lin in enumerate(layers):
        arrays[f"w{i}"] = lin.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(out / "policy.npz", activation=np.array(act), **arrays)

    # 2) 実機側で要る値 → json
    m = env.model
    meta = {
        "source": str(model_path),
        "trained_steps": int(model.num_timesteps),
        "joints": JOINTS,
        "q_home": env.q_home.round(6).tolist(),
        "action_scale": env.act_scale.tolist(),
        "q_lower": env.jrange[:, 0].round(6).tolist(),
        "q_upper": env.jrange[:, 1].round(6).tolist(),
        "control_dt": env.dt,
        "observation": ["gyro×0.25 (3)", "gravity_in_body (3)", "command×(2, 2, 0.25) (3)", "q − q_home (12)",
                        "qd×0.05 (12)", "last_action (12)", "sin(2π·phase), cos(2π·phase) (2)"],
        "gait_freq": cfg.gait_freq,
        "gait_note": "phase は 0〜1。毎周期 gait_freq × control_dt ずつ進める（PolicyController が行う）",
        "obs_scales": {"gyro": 0.25, "command": [2.0, 2.0, 0.25], "joint_vel": 0.05},
        "action": "q_target = clip(q_home + clip(action, −1, 1) × action_scale, q_lower, q_upper)",
        "network": {"layers": [list(arrays[f"w{i}"].shape[::-1]) for i in range(len(layers))], "activation": act},
        "servo_model_in_sim": {"kp": float(m.actuator_gainprm[env.aid[0], 0]), "kv": float(-m.actuator_biasprm[env.aid[0], 2]),
                               "stall_torque": float(env.nom["force"][env.aid[0], 1]), "no_load_speed": cfg.no_load_speed,
                               "back_emf_damping": float(env.bemf[0]), "joint_damping": float(env.nom["damping"][env.vadr[0]]),
                               "frictionloss": float(m.dof_frictionloss[env.vadr[0]]), "armature": float(m.dof_armature[env.vadr[0]])},
        "env": run_cfg.get("env", {}),
    }
    (out / "policy.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(HERE / "policy_runner.py", out / "policy_runner.py")

    # 3) ONNX（使えれば）
    onnx_err = export_onnx(model.policy, out / "policy.onnx")

    # 4) 確かめる
    lines = [f"方策: {model_path}（{model.num_timesteps:,} 歩）"]
    sched = schedule_for(cfg)
    sb3 = lambda o: model.predict(o, deterministic=True)[0]  # noqa: E731
    obs, vx_sb3, fell_sb3 = rollout(env, sb3, sched, seed=0)
    a_sb3 = np.array([sb3(o) for o in obs])
    pol = MLPPolicy(out / "policy.npz")
    a_np = np.array([pol.act(o) for o in obs])
    lines.append(f"観測 {len(obs)} 個で比べた行動の差の最大: SB3 と numpy {np.abs(a_sb3 - a_np).max():.2e}")
    if onnx_err is None:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out / "policy.onnx"), providers=["CPUExecutionProvider"])
            a_onnx = sess.run(None, {"obs": obs.astype(np.float32)})[0]
            lines.append(f"                              SB3 と ONNX  {np.abs(a_sb3 - a_onnx).max():.2e}")
        except ImportError:
            lines.append("ONNX: 書き出しました（onnxruntime がないので照合はしていません）")
    else:
        (out / "policy.onnx").unlink(missing_ok=True)
        lines.append(f"ONNX: 書き出せませんでした（pip install onnx onnxscript で直ることがあります）: {onnx_err[:300]}")
    t0 = time.perf_counter()
    for o in obs[:2000]:
        pol.act(o)
    us = (time.perf_counter() - t0) / min(len(obs), 2000) * 1e6
    lines.append(f"numpy 版の 1 回の計算時間: {us:.0f} µs（この PC。ラズパイ 4 では数倍〜10 倍ほどの見込み。周期は {env.dt * 1000:.0f} ms）")
    ctrl = PolicyController(out / "policy.npz")
    vx_run, obs_err, fell_run = rollout_runner(env, ctrl, sched, seed=0)
    lines.append(f"PolicyController の観測と環境の観測の差の最大: {obs_err:.2e}")
    n = min(len(vx_sb3), len(vx_run))
    lines.append(f"同じ指令の流れ（{n * env.dt:.0f} 秒）を歩かせた前後の速度の平均: SB3 {vx_sb3[:n].mean():+.3f} m/s、"
                 f"PolicyController {vx_run[:n].mean():+.3f} m/s（転倒 SB3 {'あり' if fell_sb3 else 'なし'}・"
                 f"PolicyController {'あり' if fell_run else 'なし'}）")
    text = "\n".join(lines)
    (out / "check.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"書き出し先: {out}")


if __name__ == "__main__":
    main()
