"""MuJoCo での動作確認（と、MJCF の使い方の見本）。

  python sim_check.py [--video]      （scene.xml と同じフォルダ、または kenzu の projects/quadruped/tools/ から）

1. 立ち姿勢を保つ
2. しゃがんだ姿勢（股の高さ 95mm）から 1 秒かけて立ち上がる
3. その場で足踏み（対角の脚を交互に 2cm 上げる。フィードバックなしの単純な動き）

台座の高さ・傾き・関節トルクを記録してグラフ（out/urdf/sim_check.png）にし、
--video を付けると足踏みの動画（out/urdf/sim_trot.mp4）も作る（ffmpeg と EGL が必要）。

関節角の向き（URDF/MJCF）: hip = 左脚は γ・右脚は −γ、thigh = α、calf = −β（設計の角度は度、こちらは rad）
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402

HERE = Path(__file__).resolve().parent
# scene.xml と同じフォルダに置いたときはそこを、kenzu 一式の中では out/urdf を使う
URDF_DIR = HERE if (HERE / "scene.xml").exists() else HERE.parent / "out" / "urdf"
LEGS = ["FL", "FR", "RL", "RR"]
L1, L2 = 0.100, 0.105           # 太もも・すね [m]
X_STAND = -0.017                # 立ち姿勢の足先の前後位置（股から）[m]


def ik(x, z):
    """脚の面内で股を原点とした足先 (x 前, z 上) [m] → (thigh, calf) [rad]（URDF の向き）"""
    d = math.hypot(x, z)
    c = (L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2)
    beta = math.pi - math.acos(max(-1.0, min(1.0, c)))
    ca = (L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d)
    alpha = math.atan2(-x, -z) + math.acos(max(-1.0, min(1.0, ca)))
    return alpha, -beta


def targets(feet):
    """{脚: (x, z)} → アクチュエータの順（脚ごとに hip, thigh, calf）の目標角"""
    out = []
    for leg in LEGS:
        th, ca = ik(*feet[leg])
        out += [0.0, th, ca]
    return np.array(out)


def rpy(q):
    w, x, y, z = q
    roll = math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = math.degrees(math.asin(max(-1, min(1, 2 * (w * y - z * x)))))
    return roll, pitch


def run(m, d, ctrl_fn, seconds, log, frames=None, renderer=None, cam=None, fps=30):
    n = int(seconds / m.opt.timestep)
    every = max(1, int(round(1 / (fps * m.opt.timestep))))
    for k in range(n):
        t = d.time
        d.ctrl[:] = ctrl_fn(t)
        mujoco.mj_step(m, d)
        if k % 5 == 0:
            r, p_ = rpy(d.qpos[3:7])
            log.append((d.time, d.qpos[2], r, p_, np.abs(d.actuator_force).copy()))
        if frames is not None and k % every == 0:
            renderer.update_scene(d, camera=cam)
            frames.append(renderer.render().copy())


def main(video=False):
    m = mujoco.MjModel.from_xml_path(str(URDF_DIR / "scene.xml"))
    d = mujoco.MjData(m)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    assert names[:3] == ["FL_hip", "FL_thigh", "FL_calf"], names
    stand = targets({leg: (X_STAND, -0.150) for leg in LEGS})
    crouch = targets({leg: (0.0, -0.095) for leg in LEGS})
    results = {}

    # 1. 立ち姿勢を保つ
    mujoco.mj_resetDataKeyframe(m, d, 0)
    log1 = []
    run(m, d, lambda t: stand, 2.0, log1)
    results["stand"] = log1

    # 2. しゃがみ → 立ち上がり
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.qpos[7:] = crouch
    d.qpos[2] = 0.095 + 0.003
    mujoco.mj_forward(m, d)
    log2 = []

    def rise(t):
        s = min(1.0, max(0.0, (t - 0.5) / 1.0))
        s = s * s * (3 - 2 * s)
        return crouch + (stand - crouch) * s
    run(m, d, rise, 2.5, log2)
    results["rise"] = log2

    # 3. その場で足踏み（対角の脚を交互に上げる）
    mujoco.mj_resetDataKeyframe(m, d, 0)
    log3 = []
    f, lift = 2.0, 0.020

    def trot(t):
        ramp = min(1.0, t / 0.5)
        feet = {}
        for leg in LEGS:
            ph = 0.0 if leg in ("FL", "RR") else math.pi
            z = -0.150 + ramp * lift * max(0.0, math.sin(2 * math.pi * f * t + ph))
            feet[leg] = (X_STAND, z)
        return targets(feet)
    frames, renderer, cam = None, None, None
    if video:
        frames = []
        renderer = mujoco.Renderer(m, 480, 720)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        cam.distance, cam.azimuth, cam.elevation = 0.75, 135, -18
    run(m, d, trot, 4.0, log3, frames, renderer, cam)
    results["trot"] = log3

    eff = float(m.actuator_forcerange[0, 1])
    summary = []
    for key, lg in results.items():
        tt = np.array([x[0] for x in lg])
        h = np.array([x[1] for x in lg])
        rp = np.abs(np.array([(x[2], x[3]) for x in lg]))
        F = np.array([x[4] for x in lg])
        peak = F.max(axis=0).reshape(4, 3).max(axis=0)
        summary.append(f"{key}: 最後の台座の高さ {h[-1] * 1000:.1f} mm、傾き最大 {rp.max():.1f}°、"
                       f"トルクの最大 hip {peak[0]:.2f} / thigh {peak[1]:.2f} / calf {peak[2]:.2f} N·m（上限 {eff:.2f}）")
    print("\n".join(summary))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for fam in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic"):
        try:
            from matplotlib import font_manager
            font_manager.findfont(fam, fallback_to_default=False)
            plt.rcParams["font.family"] = fam
            break
        except Exception:
            continue
    fig, axs = plt.subplots(3, 3, figsize=(15, 9), sharex="col")
    titles = {"stand": "立ち姿勢を保つ", "rise": "しゃがみ → 立ち上がり（0.5〜1.5 秒）", "trot": "その場で足踏み（2 Hz・2 cm）"}
    for c, (key, lg) in enumerate(results.items()):
        tt = np.array([x[0] for x in lg])
        axs[0, c].plot(tt, [x[1] * 1000 for x in lg])
        axs[0, c].set_title(titles[key])
        axs[0, c].set_ylabel("台座の高さ mm")
        axs[1, c].plot(tt, [x[2] for x in lg], label="roll")
        axs[1, c].plot(tt, [x[3] for x in lg], label="pitch")
        axs[1, c].set_ylabel("傾き °")
        axs[1, c].legend(loc="upper right")
        F = np.array([x[4] for x in lg]).reshape(len(lg), 4, 3).max(axis=1)
        for j, nm in enumerate(("hip", "thigh", "calf")):
            axs[2, c].plot(tt, F[:, j], label=nm)
        axs[2, c].axhline(eff, color="r", ls="--", lw=0.8)
        axs[2, c].set_ylabel("関節トルク（4 脚の最大）N·m")
        axs[2, c].set_xlabel("時間 s")
        axs[2, c].legend(loc="upper right")
        for a in axs[:, c]:
            a.grid(alpha=0.3)
    fig.suptitle("MuJoCo での動作確認（サーボの値は目安。kp=10, kv=0.2, armature=0.003）")
    fig.tight_layout()
    fig.savefig(URDF_DIR / "sim_check.png", dpi=90)
    if video and frames:
        tmp = URDF_DIR / "_frames"
        tmp.mkdir(exist_ok=True)
        from PIL import Image
        for i, fr in enumerate(frames):
            Image.fromarray(fr).save(tmp / f"{i:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(tmp / "%04d.png"),
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                        str(URDF_DIR / "sim_trot.mp4")], check=True)
        for p_ in tmp.iterdir():
            p_.unlink()
        tmp.rmdir()
    (URDF_DIR / "sim_check.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main(video="--video" in sys.argv)
