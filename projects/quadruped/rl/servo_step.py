"""サーボの硬さ（kp・kv）を実機に合わせるための、1 関節のステップ応答。

  python servo_step.py                                # シミュレーションだけ（FL_thigh に +0.3 rad のステップ）
  python servo_step.py --joint FL_calf --step -0.4
  python servo_step.py --real real.csv                # 実機の記録と重ねる
  python servo_step.py --real real.csv --fit          # kp・kv を振って、実機に一番合う値を探す
  python servo_step.py --real real.csv --fit --kp 40  # kp を決めておき（下の静的な測り方）、kv だけ探す

実機の記録の取り方: 胴体を台に固定して脚を浮かせ、全関節を立ち姿勢（policy.json の q_home）にする。
t = 0.2 秒で 1 関節だけ目標角を --step だけ動かし、その関節の現在位置を 100 Hz 以上で 1 秒ほど読む。
CSV は 2 列（t [s], q [rad]。q は URDF の向きと 0 点に直した値）。1 行目が見出しでもかまいません。

ステップの大きさで分かることが違います:
- 小さいステップ（0.05 rad など）: 応答の速さ（時定数）。ただしこのサーボは逆起電力の粘性が大きいので、
  ここから分かるのはほぼ kp ÷（kv＋粘性）だけで、kp と kv を別々には決めにくい
- 大きいステップ（0.5 rad など）: 途中はトルクが頭打ちになり、速さの上限（無負荷速度と逆起電力）が分かる
- kp そのものは、静的に測る: 決まった重さで関節に力をかけ（例: 脚を水平にして足先におもり）、
  目標角と実際の角度の差を読む。kp = トルク ÷ 角度の差。分かったら --kp で与えて kv だけ探す

合う kp・kv が分かったら、../project.py の SERVO（kp・kv）を直して `python -m kenzu urdf projects/quadruped/project.py`
で書き出し直し、学習し直してください（サーボ側の P 係数を変えて、シミュレーションに合わせる手もあります）。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from quadruped_env import JOINTS, EnvConfig, QuadrupedEnv

T_STEP = 0.2


def simulate(env: QuadrupedEnv, joint: int, step: float, kp: float | None, kv: float | None, seconds: float = 1.2):
    """胴体を空中に固定して、1 関節にステップ状の目標を与えたときの角度の変化。"""
    env.reset(seed=0)
    m, d = env.model, env.data
    if kp is not None:
        m.actuator_gainprm[env.aid, 0] = kp
        m.actuator_biasprm[env.aid, 1] = -kp
    if kv is not None:
        m.actuator_biasprm[env.aid, 2] = -kv
    mujoco.mj_resetData(m, d)
    d.qpos[:] = env.qpos_home
    d.qpos[2] = 0.5
    base = d.qpos[0:7].copy()
    target = env.q_home.copy()
    n = int(round(seconds / m.opt.timestep))
    t = np.arange(n) * m.opt.timestep
    q = np.empty(n)
    for k in range(n):
        target[joint] = env.q_home[joint] + (step if t[k] >= T_STEP else 0.0)
        d.ctrl[env.aid] = target
        mujoco.mj_step(m, d)
        d.qpos[0:7] = base                                   # 胴体は台に固定
        d.qvel[0:6] = 0.0
        q[k] = d.qpos[env.qadr[joint]]
    m.actuator_gainprm[env.aid, 0] = env.nom["gain"][env.aid]
    m.actuator_biasprm[env.aid, 1] = env.nom["bias1"][env.aid]
    m.actuator_biasprm[env.aid, 2] = env.nom["bias2"][env.aid]
    return t, q - env.q_home[joint]


def metrics(t, dq, step):
    """10→90% の立ち上がり時間、63% に届くまでの時間（時定数の目安）、行き過ぎ、最後のずれ。"""
    y = dq / step
    after = t >= T_STEP
    ta, ya = t[after], y[after]
    def first(level):
        return ta[np.argmax(ya >= level)] if (ya >= level).any() else float("nan")
    return dict(rise_s=first(0.9) - first(0.1), tau_s=first(0.632) - T_STEP, overshoot=max(0.0, ya.max() - 1.0),
                final_err=1.0 - ya[-max(1, len(ya) // 10):].mean())


def load_real(path):
    raw = np.genfromtxt(path, delimiter=",", skip_header=0)
    if np.isnan(raw[0]).any():
        raw = raw[1:]
    t, q = raw[:, 0], raw[:, 1]
    q0 = q[t < T_STEP].mean() if (t < T_STEP).any() else q[0]
    return t, q - q0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", default="FL_thigh", help="FL_hip・FL_thigh・FL_calf など")
    ap.add_argument("--step", type=float, default=0.3, help="目標角のステップ [rad]")
    ap.add_argument("--kp", type=float, default=None, help="シミュレーションの kp（既定はモデルの値）")
    ap.add_argument("--kv", type=float, default=None)
    ap.add_argument("--real", default=None, help="実機の記録（CSV: t, q）")
    ap.add_argument("--fit", action="store_true", help="実機に一番合う kp・kv を探す")
    ap.add_argument("--out", default="servo_step.png")
    a = ap.parse_args()

    name = a.joint if a.joint.endswith("_joint") else a.joint + "_joint"
    j = JOINTS.index(name)
    env = QuadrupedEnv(EnvConfig(randomize=False, obs_noise=False, init_q_noise=0.0))
    env.reset(seed=0)
    kp0, kv0 = float(env.nom["gain"][env.aid[j]]), float(-env.nom["bias2"][env.aid[j]])
    curves = {f"シミュレーション（kp {a.kp or kp0:g}, kv {a.kv or kv0:g}）": simulate(env, j, a.step, a.kp, a.kv)}
    real = load_real(a.real) if a.real else None
    lines = []
    if real is not None and a.fit:
        best = None
        kps = [a.kp] if a.kp else np.geomspace(3, 150, 18)
        for kp in kps:
            for kv in np.geomspace(0.02, 3, 25 if a.kp else 14):
                t, dq = simulate(env, j, a.step, kp, kv)
                err = np.sqrt(np.mean((np.interp(real[0], t, dq) - real[1]) ** 2))
                if best is None or err < best[0]:
                    best = (err, kp, kv)
        err, kp, kv = best
        curves[f"合わせた値（kp {kp:.1f}, kv {kv:.2f}）"] = simulate(env, j, a.step, kp, kv)
        lines.append(f"実機に一番合う値: kp {kp:.1f} N·m/rad、kv {kv:.2f} N·m·s/rad（ずれの RMS {np.degrees(err):.2f}°）")
        if (not a.kp and (kp >= 149 or kp <= 3.1)) or kv >= 2.9 or kv <= 0.021:
            lines.append("  探した範囲の端です。servo_step.py の範囲を広げて探し直してください")
        if not a.kp:
            lines.append("  注意: kp と kv は別々には決まりにくく（応答の速さが同じになる組み合わせが多い）、"
                         "上の値はその中の一つです。kp を静的に測って --kp で与えると kv が決まります")
    rows = list(curves.items()) + ([("実機", real)] if real is not None else [])
    for lab, (t, dq) in rows:
        mt = metrics(t, dq, a.step)
        lines.append(f"{lab}: 63% まで {mt['tau_s'] * 1000:.0f} ms、立ち上がり（10→90%）{mt['rise_s'] * 1000:.0f} ms、"
                     f"行き過ぎ {mt['overshoot'] * 100:.0f}%、最後のずれ {mt['final_err'] * 100:.1f}%")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from play import find_font
    fam, _ = find_font()
    if fam:
        plt.rcParams["font.family"] = fam
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = ["#257de0", "#f47230"]
    for i, (lab, (t, dq)) in enumerate(curves.items()):
        ax.plot(t, np.degrees(dq), color=cols[i % 2], lw=2, label=lab)
    if real is not None:
        ax.plot(real[0], np.degrees(real[1]), color="#191919", lw=0, marker="o", ms=3, label="実機")
    ax.axhline(np.degrees(a.step), color="#9c9c9c", lw=1, ls="--")
    ax.set_xlabel("時間 s")
    ax.set_ylabel(f"{a.joint} の角度の変化 °")
    ax.set_title(f"{a.joint} に {np.degrees(a.step):+.0f}° のステップ（胴体を固定、脚は浮かせる）", loc="left", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.out, dpi=100)
    print(f"グラフ: {a.out}")


if __name__ == "__main__":
    main()
