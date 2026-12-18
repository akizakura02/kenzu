"""4 脚ロボットの歩行を学習する MuJoCo 環境（Gymnasium 互換）。

- モデル: kenzu が書き出した MJCF（`scene.xml`）。サーボは MJCF の位置アクチュエータ（kp・kv・最大トルク）
- 行動: 12 関節の目標角。立ち姿勢からのずれ（−1〜1）× action_scale [rad]。50 Hz（物理は 500 Hz）
- サーボ: 位置制御（kp・kv、最大トルクで頭打ち）に、モータの逆起電力（速く回るほど出せるトルクが下がり、
  無負荷速度で 0 になる特性）を関節の粘性として加えている
- 観測（実機でも得られるものだけ。47 個）:
    角速度（IMU）、重力の向き（IMU の姿勢から）、速度の指令（前後・左右・旋回）、
    関節角（立ち姿勢からのずれ）、関節角速度、前回の行動、歩調の時計（sin・cos）
- 報酬: 指令した速度に合わせると＋、時計に合わせた速歩（対角の脚が交互）の接地で＋、
  姿勢の乱れ・無駄な力・ばたつき・脚以外の接地などは −（REWARD_WEIGHTS）
- 実機に移すための乱数化: 床の摩擦、胴体の重さ、サーボのゲインと力、観測のノイズ、押し、1 ステップの遅れ

  env = QuadrupedEnv()                       # 既定の設定
  obs, info = env.reset(seed=0)
  obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

HERE = Path(__file__).resolve().parent
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf")]


def default_model_path() -> Path:
    """kenzu のプロジェクトの中なら書き出し先（../out/urdf）、単体で配ったものなら rl/model/ のモデルを使う。"""
    for cand in (HERE.parent / "out" / "urdf" / "scene.xml", HERE / "model" / "scene.xml"):
        if cand.exists():
            return cand
    raise FileNotFoundError("scene.xml が見つかりません（../out/urdf/ か rl/model/ に置くか、EnvConfig.model_path で指定）")


# 報酬の重み（1 秒あたり。1 ステップの報酬 = Σ 重み × 項 × 制御周期）
REWARD_WEIGHTS = {
    "tracking_lin_vel": 1.5,     # 前後・左右の速度を指令に合わせる（＋）
    "tracking_ang_vel": 1.0,     # 旋回の速さを指令に合わせる（＋）
    "feet_air_time": 1.0,        # 足をしっかり上げて歩く（＋。0.15 秒より長い遊脚で正）
    "gait_contact": 0.6,         # 時計に合わせて対角の脚を交互に着く（＋。止まる指令では 4 脚とも接地）
    "lin_vel_z": -2.0,           # 上下に跳ねない
    "ang_vel_xy": -0.05,         # 横揺れ・縦揺れしない
    "orientation": -5.0,         # 胴体を水平に
    "base_height": -30.0,        # 胴体の高さを保つ
    "torques": -0.01,            # 無駄な力を使わない（電池とサーボの発熱）
    "dof_acc": -2.5e-7,          # 関節をガクガク動かさない
    "action_rate": -0.01,        # 指令をなめらかに
    "hip_pos": -0.5,             # 脚を横に開きすぎない
    "collision": -1.0,           # 太もも・すねで地面に触れない
    "feet_slip": -0.1,           # 接地中の足を滑らせない
    "dof_pos_limits": -10.0,     # 関節の可動範囲の端に寄らない
    "stand_still": -0.5,         # 指令 0 のときは立ち姿勢で止まる
    "termination": -10.0,        # 転倒（1 回だけ）
}


@dataclass
class EnvConfig:
    model_path: str | None = None
    control_dt: float = 0.02               # 50 Hz
    episode_s: float = 20.0
    action_scale: tuple = (0.25, 0.5, 0.5)  # rad（外転・股・ひざ）。立ち姿勢から ± この角度まで動かせる
    # 指令（m/s, m/s, rad/s）
    cmd_vx: tuple = (-0.2, 0.4)
    cmd_vy: tuple = (-0.15, 0.15)
    cmd_wz: tuple = (-0.8, 0.8)
    cmd_resample_s: float = 5.0
    zero_cmd_prob: float = 0.1
    tracking_sigma_lin: float = 0.04       # (m/s)²
    tracking_sigma_ang: float = 0.08       # (rad/s)²
    air_time_target: float = 0.15          # s（時計の遊脚は約 0.19 秒）
    # 歩調の時計（観測に sin・cos で入れる）。対角の脚（左前と右後・右前と左後）が半周期ずれて交互に遊脚
    gait_freq: float = 2.5                 # Hz（0 で時計なし）
    gait_offsets: tuple = (0.0, 0.5, 0.5, 0.0)   # FL, FR, RL, RR の位相のずれ（速歩）
    base_height_target: float = 0.150      # m（外転軸の高さ）
    soft_limit: float = 0.9                # 可動範囲のこの割合を超えると罰
    # モータの逆起電力: 関節に 最大トルク／無負荷速度 の粘性を足す。位置制御の出力が頭打ちのとき、
    # 回る向きに出せるトルクは 最大トルク ×（1 − 速度／無負荷速度）になる（DC モータの直線の特性）
    motor_model: bool = True
    no_load_speed: float = 4.72            # rad/s（STS3215 12V の無負荷速度）
    reward_weights: dict = field(default_factory=lambda: dict(REWARD_WEIGHTS))
    # 実機へ移すための乱数化
    randomize: bool = True
    friction: tuple = (0.5, 1.25)
    added_mass: tuple = (-0.10, 0.30)      # kg（胴体）
    kp_scale: tuple = (0.8, 1.2)
    kv_scale: tuple = (0.7, 1.3)
    strength_scale: tuple = (0.85, 1.15)   # 最大トルク
    no_load_scale: tuple = (0.9, 1.1)      # 無負荷速度
    push_interval_s: tuple = (4.0, 8.0)
    push_vel: float = 0.3                  # m/s
    action_delay_prob: float = 0.5         # この確率でエピソード中ずっと 1 ステップ遅れる
    init_q_noise: float = 0.1              # rad
    obs_noise: bool = True
    noise_gyro: float = 0.2                # rad/s
    noise_gravity: float = 0.05
    noise_q: float = 0.01                  # rad
    noise_qd: float = 1.5                  # rad/s
    # 終了条件
    min_height: float = 0.05               # m
    max_tilt: float = 0.8                  # rad
    render_size: tuple = (480, 640)


class QuadrupedEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        self.cfg = c = config or EnvConfig()
        path = Path(c.model_path) if c.model_path else default_model_path()
        self.model = m = mujoco.MjModel.from_xml_path(str(path))
        self.data = mujoco.MjData(m)
        self.render_mode = render_mode
        self.n_sub = max(1, int(round(c.control_dt / m.opt.timestep)))
        self.dt = self.n_sub * m.opt.timestep
        self.max_steps = int(round(c.episode_s / self.dt))
        # 名前 → 番号
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.jrange = m.jnt_range[jid].copy()
        aid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n.replace("_joint", "")) for n in JOINTS]
        self.aid = np.array(aid)
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.q_home = m.key_qpos[key][self.qadr].copy()
        self.qpos_home = m.key_qpos[key].copy()
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)  # noqa: E731
        self.floor = gid("floor")
        self.foot_geoms = np.array([gid(f"{leg}_foot_col") for leg in LEGS])
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
        self.base_geoms = np.array([i for i, n in enumerate(names) if n.startswith("base_")])
        self.leg_geoms = np.array([i for i, n in enumerate(names) if ("_thigh_" in n or "_calf_" in n or "_hip_" in n)])
        self.foot_sites = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_foot_site") for leg in LEGS])
        self.gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        self.base_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.hip_idx = np.array([0, 3, 6, 9])
        sc = np.atleast_1d(np.asarray(c.action_scale, dtype=float))
        assert sc.size in (1, 3, 12), "action_scale は 1 個・3 個（外転・股・ひざ）・12 個のどれか"
        self.act_scale = np.tile(sc, 12 // sc.size)
        # 乱数化のための元の値
        self.nom = dict(friction=m.geom_friction.copy(), mass=m.body_mass[self.base_body], damping=m.dof_damping.copy(),
                        gain=m.actuator_gainprm[:, 0].copy(), bias1=m.actuator_biasprm[:, 1].copy(),
                        bias2=m.actuator_biasprm[:, 2].copy(), force=m.actuator_forcerange.copy())
        self.action_space = spaces.Box(-1.0, 1.0, (12,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (47,), np.float32)
        self._renderer = None
        self.rng = np.random.default_rng()

    # ------------------------------------------------------------------
    def _randomize(self):
        c, m, r = self.cfg, self.model, self.rng
        m.geom_friction[:] = self.nom["friction"]
        m.body_mass[self.base_body] = self.nom["mass"]
        m.actuator_gainprm[:, 0] = self.nom["gain"]
        m.actuator_biasprm[:, 1] = self.nom["bias1"]
        m.actuator_biasprm[:, 2] = self.nom["bias2"]
        m.actuator_forcerange[:] = self.nom["force"]
        m.dof_damping[:] = self.nom["damping"]
        self.delay = False
        self.w0 = c.no_load_speed
        if c.randomize:
            self._randomize_params()
        # 逆起電力の粘性。歯車の摩擦と粘性を含めて、無負荷で回したときの速さが無負荷速度になるように決める
        ts, fl, dmp = m.actuator_forcerange[self.aid, 1], m.dof_frictionloss[self.vadr], self.nom["damping"][self.vadr]
        self.bemf = np.clip((ts - fl) / self.w0 - dmp, 0.0, None) if c.motor_model else np.zeros(12)
        m.dof_damping[self.vadr] = self.nom["damping"][self.vadr] + self.bemf

    def _randomize_params(self):
        c, m, r = self.cfg, self.model, self.rng
        mu = r.uniform(*c.friction)
        m.geom_friction[self.floor, 0] = mu
        m.geom_friction[self.foot_geoms, 0] = mu
        m.body_mass[self.base_body] = self.nom["mass"] + r.uniform(*c.added_mass)
        kp = self.nom["gain"] * r.uniform(*c.kp_scale, size=m.nu)
        m.actuator_gainprm[:, 0] = kp
        m.actuator_biasprm[:, 1] = -kp
        m.actuator_biasprm[:, 2] = self.nom["bias2"] * r.uniform(*c.kv_scale, size=m.nu)
        m.actuator_forcerange[:] = self.nom["force"] * r.uniform(*c.strength_scale, size=(m.nu, 1))
        self.w0 = c.no_load_speed * r.uniform(*c.no_load_scale)
        self.delay = r.random() < c.action_delay_prob

    def _sample_cmd(self):
        c, r = self.cfg, self.rng
        if r.random() < c.zero_cmd_prob:
            self.cmd = np.zeros(3)
        else:
            self.cmd = np.array([r.uniform(*c.cmd_vx), r.uniform(*c.cmd_vy), r.uniform(*c.cmd_wz)])
            if np.linalg.norm(self.cmd[:2]) < 0.05:
                self.cmd[:2] = 0.0

    def set_command(self, vx, vy=0.0, wz=0.0):
        """外から速度を指令する（評価・操縦用）。次の再サンプルまで保持。"""
        self.cmd = np.array([vx, vy, wz], dtype=float)
        self.cmd_timer = 1e9

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c, m, d = self.cfg, self.model, self.data
        self._randomize()
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.qpos_home
        yaw = self.rng.uniform(-math.pi, math.pi)
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        d.qpos[self.qadr] = self.q_home + self.rng.uniform(-c.init_q_noise, c.init_q_noise, 12)
        d.qpos[self.qadr] = np.clip(d.qpos[self.qadr], self.jrange[:, 0], self.jrange[:, 1])
        d.qpos[2] += 0.005
        d.ctrl[self.aid] = self.q_home
        mujoco.mj_forward(m, d)
        self.steps = 0
        self.last_action = np.zeros(12)
        self.prev_action = np.zeros(12)
        self.last_qd = np.zeros(12)
        self.air_time = np.zeros(4)
        self.last_contact = np.zeros(4, bool)
        self.last_feet = d.site_xpos[self.foot_sites].copy()
        self._sample_cmd()
        self.cmd_timer = c.cmd_resample_s
        self.phase = self.rng.random() if c.gait_freq > 0 else 0.0
        self.push_timer = self.rng.uniform(*c.push_interval_s)
        self.ep_terms = {k: 0.0 for k in c.reward_weights}
        if options and "command" in options:
            self.set_command(*options["command"])
        return self._obs(), {}

    # ------------------------------------------------------------------
    def _base_state(self):
        d = self.data
        R = d.xmat[self.base_body].reshape(3, 3)
        v_local = R.T @ d.qvel[0:3]
        w_local = d.qvel[3:6].copy()
        g_local = R.T @ np.array([0.0, 0.0, -1.0])
        return R, v_local, w_local, g_local

    def _obs(self):
        c, d, r = self.cfg, self.data, self.rng
        _, _, _, g = self._base_state()
        gyro = d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        q = d.qpos[self.qadr] - self.q_home
        qd = d.qvel[self.vadr].copy()
        if c.obs_noise:
            gyro += r.uniform(-1, 1, 3) * c.noise_gyro
            g += r.uniform(-1, 1, 3) * c.noise_gravity
            q += r.uniform(-1, 1, 12) * c.noise_q
            qd += r.uniform(-1, 1, 12) * c.noise_qd
        clock = [math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)] if c.gait_freq > 0 else [0.0, 0.0]
        obs = np.concatenate([gyro * 0.25, g, self.cmd * np.array([2.0, 2.0, 0.25]), q, qd * 0.05, self.last_action, clock])
        return obs.astype(np.float32)

    def stance_mask(self, moving: bool):
        """時計から決まる、いま接地しているべき脚（True）。遊脚は各脚の位相の前半。止まる指令なら全部接地。"""
        if not moving or self.cfg.gait_freq <= 0:
            return np.ones(4, bool)
        ph = (self.phase + np.asarray(self.cfg.gait_offsets)) % 1.0
        return np.sin(2 * np.pi * ph) <= 0.1                 # 境目のあたりは両脚接地でよい

    def _contacts(self):
        d = self.data
        n = d.ncon
        if n == 0:
            return np.zeros(4, bool), 0, False
        g = np.stack([d.contact.geom1[:n], d.contact.geom2[:n]], axis=1)
        with_floor = (g == self.floor).any(axis=1)
        other = np.where(g[:, 0] == self.floor, g[:, 1], g[:, 0])[with_floor]
        feet = np.isin(self.foot_geoms, other)
        legs = int(np.isin(other, self.leg_geoms).sum())
        base = bool(np.isin(other, self.base_geoms).any())
        return feet, legs, base

    def step(self, action):
        c, m, d = self.cfg, self.model, self.data
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        applied = self.prev_action if self.delay else a
        target = np.clip(self.q_home + applied * self.act_scale, self.jrange[:, 0], self.jrange[:, 1])
        d.ctrl[self.aid] = target
        mujoco.mj_step(m, d, nstep=self.n_sub)
        self.steps += 1
        dt = self.dt
        self.phase = (self.phase + c.gait_freq * dt) % 1.0
        # 押す・指令を変える
        self.push_timer -= dt
        if c.randomize and self.push_timer <= 0:
            d.qvel[0:2] += self.rng.uniform(-c.push_vel, c.push_vel, 2)
            self.push_timer = self.rng.uniform(*c.push_interval_s)
        self.cmd_timer -= dt
        if self.cmd_timer <= 0:
            self._sample_cmd()
            self.cmd_timer = c.cmd_resample_s
        # 状態
        R, v, w, g = self._base_state()
        q = d.qpos[self.qadr]
        qd = d.qvel[self.vadr]
        qdd = (qd - self.last_qd) / dt
        tau = d.actuator_force[self.aid] - self.bemf * qd     # モータが実際に出しているトルク
        feet, n_leg_contacts, base_contact = self._contacts()
        feet_pos = d.site_xpos[self.foot_sites]
        feet_vel = (feet_pos - self.last_feet) / dt
        self.last_feet = feet_pos.copy()
        contact_filt = feet | self.last_contact
        first_contact = (self.air_time > 0) & contact_filt
        self.air_time += dt
        moving = np.linalg.norm(self.cmd[:2]) > 0.05 or abs(self.cmd[2]) > 0.1
        lo, hi = self.jrange[:, 0], self.jrange[:, 1]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * c.soft_limit
        # 終了
        height = d.qpos[2]
        tilt = math.acos(max(-1.0, min(1.0, -g[2])))
        terminated = bool(base_contact or height < c.min_height or tilt > c.max_tilt)
        truncated = self.steps >= self.max_steps
        terms = {
            "tracking_lin_vel": math.exp(-float(np.sum((self.cmd[:2] - v[:2]) ** 2)) / c.tracking_sigma_lin),
            "tracking_ang_vel": math.exp(-float((self.cmd[2] - w[2]) ** 2) / c.tracking_sigma_ang),
            "feet_air_time": float(np.sum((self.air_time - c.air_time_target) * first_contact)) if moving else 0.0,
            "gait_contact": float(np.mean(np.where(feet == self.stance_mask(moving), 1.0, -0.3))) if c.gait_freq > 0 else 0.0,
            "lin_vel_z": float(v[2] ** 2),
            "ang_vel_xy": float(np.sum(w[:2] ** 2)),
            "orientation": float(np.sum(g[:2] ** 2)),
            "base_height": float((height - c.base_height_target) ** 2),
            "torques": float(np.sum(tau ** 2)),
            "dof_acc": float(np.sum(qdd ** 2)),
            "action_rate": float(np.sum((a - self.last_action) ** 2)),
            "hip_pos": float(np.sum(q[self.hip_idx] ** 2)),
            "collision": float(n_leg_contacts),
            "feet_slip": float(np.sum(np.sum(feet_vel[:, :2] ** 2, axis=1) * feet)),
            "dof_pos_limits": float(np.sum(np.clip(np.abs(q - mid) - half, 0, None))),
            "stand_still": float(np.sum(np.abs(q - self.q_home))) if not moving else 0.0,
            "termination": 1.0 / dt if terminated else 0.0,
        }
        reward = 0.0
        for k, wgt in c.reward_weights.items():
            rk = wgt * terms[k] * dt
            reward += rk
            self.ep_terms[k] += rk
        self.air_time *= ~contact_filt
        self.last_contact = feet
        self.last_qd = qd.copy()
        self.prev_action = a
        self.last_action = a
        info = {"cmd": self.cmd.copy(), "base_vel": v.copy(), "yaw_rate": float(w[2])}
        if terminated or truncated:
            info["episode_terms"] = dict(self.ep_terms)
            info["episode_seconds"] = self.steps * dt
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def render(self):
        if self._renderer is None:
            h, w = self.cfg.render_size
            self._renderer = mujoco.Renderer(self.model, h, w)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._cam.trackbodyid = self.base_body
            self._cam.distance, self._cam.azimuth, self._cam.elevation = 0.8, 135, -18
        self._renderer.update_scene(self.data, camera=self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# ----------------------------------------------------------------------
def _self_check():
    """環境の簡単な確かめ。報酬を変えたら、まずこれで「歩く ＞ 立つ」の順になっているかを見る。

      python quadruped_env.py
    """
    import time
    import warnings
    from gymnasium.utils.env_checker import check_env
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(QuadrupedEnv(), skip_render_check=True)
    print("Gymnasium の検査: OK")
    env = QuadrupedEnv(EnvConfig(randomize=False, obs_noise=False))
    env.reset(seed=0)
    t0 = time.time()
    for _ in range(500):
        env.step(np.zeros(12))
    print(f"速さ: {500 / (time.time() - t0):.0f} 周期／秒（1 プロセス）")

    def trot(A, B, shift=0.0):
        """時計に合わせた決まった軌道の速歩（遊脚で足を上げて前へ、接地で後ろへ）。"""
        def act():
            a = np.zeros(12)
            for i in range(4):
                ph = 2 * math.pi * ((env.phase + env.cfg.gait_offsets[i] + shift) % 1.0)
                a[3 * i + 1] = A * math.cos(ph) / env.act_scale[1]
                a[3 * i + 2] = -B * max(0.0, math.sin(ph)) / env.act_scale[2]
            return np.clip(a, -1, 1)
        return act

    cases = [("立ったまま", lambda: np.zeros(12)), ("その場で足踏み", trot(0.0, 0.45)),
             ("時計に合わせた速歩", trot(0.3, 0.45)), ("時計と逆の速歩", trot(0.3, 0.45, 0.5))]
    print("前進 0.25 m/s の指令で 10 秒動かしたときの、1 秒あたりの報酬（「時計に合わせた速歩」がいちばん大きくなるはず）")
    for name, pol in cases:
        env.reset(seed=1, options={"command": (0.25, 0.0, 0.0)})
        vx = []
        for k in range(500):
            _, _, term, _, info = env.step(pol())
            vx.append(info["base_vel"][0])
            if term:
                break
        total = sum(env.ep_terms.values()) / (len(vx) * env.dt)
        top = sorted(env.ep_terms.items(), key=lambda kv: -abs(kv[1]))[:4]
        print(f"  {name:12s} {total:+.3f}/s  前後 {np.mean(vx[50:]):+.3f} m/s  {'転倒 ' if term else ''}"
              + "、".join(f"{k} {v:+.2f}" for k, v in top))


if __name__ == "__main__":
    _self_check()

