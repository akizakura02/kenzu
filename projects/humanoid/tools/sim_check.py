"""ヒューマノイドの動作確認（MuJoCo）: 立つ・しゃがむ・押される・歩く。モーターのトルクと速度が規格に収まるかを記録する。

  python sim_check.py                    # scene.xml と同じフォルダで。結果は sim_check.txt / sim_check.png
  python sim_check.py --video            # 歩く動画 sim_walk.mp4 も作る（ffmpeg が必要）
  python sim_check.py --only walk --step 0.25 --time 0.65

歩き方は学習ではなく、昔からある ZMP 予見制御（カート・テーブル模型）。足の置き場所と重心の軌道を先に計算し、逆運動学で関節の目標にする。
関節の指令は実機の MIT モードと同じ形（目標の角度・速度・Kp・Kd・足し込みトルク）で、重心のずれは足首と股の目標で直す。
"""
import argparse
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco                                                        # noqa: E402

G = 9.81
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
MOTOR = {"hip_pitch": "RS04", "hip_roll": "RS04", "hip_yaw": "RS03", "knee": "RS04", "ankle_pitch": "RS03", "ankle_roll": "RS02", "waist_yaw": "RS03",
         "shoulder_pitch": "RS06", "shoulder_roll": "RS06", "shoulder_yaw": "RS02", "elbow": "RS02", "wrist_roll": "RS05"}
# RobStride の規格: ピーク N·m、定格 N·m、無負荷 rad/s、N·m/Arms、線間抵抗 Ω。角の点 = ピークトルクを保てる最高速度 rad/s（48V の T–N 曲線の読み取り）
SPEC = {"RS04": (120, 35, 20.9, 2.10, 0.16, 9.9), "RS03": (60, 20, 20.4, 2.36, 0.39, 12.6), "RS06": (36, 11, 50.3, 1.10, 0.23, 25.0), "RS02": (17, 7, 42.9, 1.22, 0.55, 22.9), "RS05": (5.5, 1.8, 50.3, 0.94, 2.72, 25.0)}


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class Robot:
    def __init__(self, scene):
        self.m = m = mujoco.MjModel.from_xml_path(str(scene))
        self.d = mujoco.MjData(m)
        self.kd = mujoco.MjData(m)                                    # 目標の姿勢の計算用
        mujoco.mj_resetDataKeyframe(m, self.d, 0)
        mujoco.mj_forward(m, self.d)
        self.home = self.d.qpos.copy()
        self.act = [m.actuator(i).name for i in range(m.nu)]
        self.jid = [m.actuator_trnid[i, 0] for i in range(m.nu)]
        self.qa = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.va = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.kp = m.actuator_gainprm[:, 0].copy()
        self.kv = -m.actuator_biasprm[:, 2].copy()
        self.peak = m.actuator_forcerange[:, 1].copy()
        self.idx = {n: i for i, n in enumerate(self.act)}
        b = lambda n: m.body_pos[m.body(n).id]
        self.hy = b("left_hip_pitch_link")[1]
        self.L1 = -b("left_knee_link")[2]
        self.L2 = -b("left_ankle_pitch_link")[2]
        self.da = -b("left_ankle_roll_link")[2]
        self.hs = -m.site_pos[m.site("left_foot_site").id][2]          # 足首ロール軸の高さ（足裏から）
        self.mass = float(m.body_subtreemass[0])
        self.foot = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
        self.pelvis, self.torso = m.body("pelvis").id, m.body("torso_link").id
        self.mimic = [(m.eq_obj1id[i], m.eq_obj2id[i], m.eq_data[i, 1]) for i in range(m.neq)]

    # ---- 逆運動学（hum/body.py と同じ解き方、rad・m）
    def leg_ik(self, R, p, left):
        if not left:
            S = np.diag([1.0, -1.0, 1.0])
            q = self.leg_ik(S @ R @ S, S @ p, True)
            return np.array([q[0], -q[1], -q[2], q[3], q[4], -q[5]])
        h = np.array([0.0, self.hy, 0.0])
        g = lambda a: float((h - p - R @ rx(-a) @ np.array([0, 0, self.da])) @ (R @ rx(-a))[:, 1])
        a = 0.0
        for _ in range(8):
            e = 1e-6
            s = g(a) / ((g(a + e) - g(a - e)) / (2 * e))
            a -= s
            if abs(s) < 1e-11:
                break
        Rb = R @ rx(-a)
        v = h - p - Rb @ np.array([0, 0, self.da])
        d = min(float(np.linalg.norm(v)), (self.L1 + self.L2) * 0.9995)
        knee = math.pi - math.acos((self.L1 ** 2 + self.L2 ** 2 - d * d) / (2 * self.L1 * self.L2))
        vb = Rb.T @ v
        sh = math.atan2(vb[0], vb[2]) + math.asin(self.L1 * math.sin(knee) / d)
        Rt = Rb @ ry(sh - knee)
        return np.array([math.atan2(Rt[0, 2], Rt[2, 2]), math.asin(-Rt[1, 2]), math.atan2(Rt[1, 0], Rt[1, 1]), knee, -sh, a])

    def set_pose(self, data, base, Rb, qj):
        """data に姿勢を入れる（qj = 駆動関節の角）"""
        data.qpos[:] = self.home
        data.qpos[:3] = base
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rb.flatten())
        data.qpos[3:7] = q
        data.qpos[self.qa] = qj
        for a, b, k in self.mimic:
            data.qpos[self.m.jnt_qposadr[a]] = k * data.qpos[self.m.jnt_qposadr[b]]

    def joints(self, base, Rb, feet, arms=None):
        """骨盤の位置・向きと両足首（ロール軸の中心）の位置・向き → 駆動関節の角"""
        qj = self.home[self.qa].copy()
        for k, (Rf, pf) in enumerate(feet):
            q = self.leg_ik(Rb.T @ Rf, Rb.T @ (pf - base), k == 0)
            qj[[self.idx[("left_" if k == 0 else "right_") + j] for j in LEG]] = q
        for n, v in (arms or {}).items():
            qj[self.idx[n]] = v
        return qj


# ------------------------------------------------------------ 予見制御（梶田の方法）
def preview_gain(zc, dt, N, Qe=1.0, R=1e-6):
    A = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
    B = np.array([[dt ** 3 / 6], [dt * dt / 2], [dt]])
    C = np.array([[1, 0, -zc / G]])
    At = np.block([[np.eye(1), C @ A], [np.zeros((3, 1)), A]])
    Bt = np.vstack([C @ B, B])
    It = np.array([[1.0], [0], [0], [0]])
    Q = np.zeros((4, 4))
    Q[0, 0] = Qe
    P = Q.copy()
    for _ in range(20000):
        K = np.linalg.solve(R + Bt.T @ P @ Bt, Bt.T @ P @ At)
        Pn = At.T @ P @ At - At.T @ P @ Bt @ K + Q
        if np.abs(Pn - P).max() < 1e-10 * max(1, np.abs(Pn).max()):
            P = Pn
            break
        P = Pn
    K = np.linalg.solve(R + Bt.T @ P @ Bt, Bt.T @ P @ At)
    Ac = At - Bt @ K
    Gp, X = [], -Ac.T @ P @ It
    Gp.append(float(-K[0, 0]))
    for _ in range(1, N):
        Gp.append(float(np.linalg.solve(R + Bt.T @ P @ Bt, Bt.T @ X)[0, 0]))
        X = Ac.T @ X
    return A, B, C, float(K[0, 0]), K[0, 1:], np.array(Gp)


def preview(zref, zc, dt, x0=0.0, Np=320):
    """ZMP の目標 zref → 重心の位置・速度・加速度"""
    A, B, C, Gi, Gx, Gp = preview_gain(zc, dt, Np)
    x = np.array([x0, 0.0, 0.0])
    e, out = 0.0, []
    z = np.r_[zref, np.full(Np + 1, zref[-1])]
    for k in range(len(zref)):
        e += float((C @ x)[0]) - z[k]
        u = -Gi * e - Gx @ x - Gp @ z[k + 1:k + 1 + Np]
        out.append(x.copy())
        x = A @ x + B[:, 0] * u
    return np.array(out)


def smooth(t):
    """0→1 のなめらかな曲線（両端の速度・加速度 0）"""
    t = min(max(t, 0.0), 1.0)
    return t ** 3 * (10 - 15 * t + 6 * t * t)


# ------------------------------------------------------------ 動きの設計（目標の列を先に全部作る）
class Plan:
    """dt きざみの目標: 骨盤・足・関節角・重心・ZMP・支持脚"""

    def __init__(self, rb, dt=0.005):
        self.rb, self.dt = rb, dt
        self.base, self.feet, self.arms, self.zmp, self.sup, self.com = [], [], [], [], [], []

    def finish(self, zc, com_z, pitch=0.0, it=4):
        """重心の軌道（com）に合うように骨盤の位置を決め、関節角と足し込みトルクを計算する"""
        rb, n = self.rb, len(self.zmp)
        com = np.array(self.com)
        Rb = ry(pitch)
        base = np.c_[com[:, 0], com[:, 1], np.asarray(com_z) if np.ndim(com_z) else np.full(n, com_z)]
        Q = np.zeros((n, rb.m.nu))
        off = None
        for k in range(n):
            if off is None:
                off = np.zeros(3)
            for _ in range(it):
                b = base[k] + [off[0], off[1], 0.0]
                Q[k] = rb.joints(b, Rb, self.feet[k], self.arms[k])
                rb.set_pose(rb.kd, b, Rb, Q[k])
                mujoco.mj_kinematics(rb.m, rb.kd)
                mujoco.mj_comPos(rb.m, rb.kd)
                err = com[k, :2] - rb.kd.subtree_com[0][:2]
                off[:2] += err
                if np.abs(err).max() < 2e-5:
                    break
            base[k] += [off[0], off[1], 0.0]
        self.Q, self.B, self.Rb = Q, base, Rb
        self.dQ = np.gradient(Q, self.dt, axis=0)
        self.feedforward()
        return self

    def feedforward(self):
        """逆動力学: 目標の動きに要る関節トルク。床からの力は、支持脚（両足のときは ZMP の位置で配分）にかける"""
        rb, m = self.rb, self.rb.m
        d = mujoco.MjData(m)
        n = len(self.Q)
        QP = np.zeros((n, m.nq))
        for k in range(n):
            rb.set_pose(d, self.B[k], self.Rb, self.Q[k])
            QP[k] = d.qpos
        V, Acc = np.zeros((n, m.nv)), np.zeros((n, m.nv))
        for k in range(1, n - 1):
            mujoco.mj_differentiatePos(m, V[k], 2 * self.dt, QP[k - 1], QP[k + 1])
        ker = np.hanning(9)
        ker /= ker.sum()
        for j in range(m.nv):
            V[:, j] = np.convolve(np.pad(V[:, j], 4, "edge"), ker, "valid")
        Acc[1:-1] = (V[2:] - V[:-2]) / (2 * self.dt)
        tau = np.zeros((n, m.nu))
        self.zmp_mb = np.zeros((n, 2))
        fric = m.dof_frictionloss.copy()
        m.dof_frictionloss[:] = 0
        for k in range(n):
            d.qpos[:], d.qvel[:], d.qacc[:] = QP[k], V[k], Acc[k]
            mujoco.mj_fwdPosition(m, d)
            mujoco.mj_fwdVelocity(m, d)
            h = np.zeros(m.nv)
            mujoco.mj_mulM(m, d, h, d.qacc)
            h += d.qfrc_bias - d.qfrc_passive
            # 体全体の力の釣り合い → 床からの合力と、原点まわりのモーメント
            F = h[:3].copy()
            Mw = d.xmat[rb.pelvis].reshape(3, 3) @ h[3:6] + np.cross(d.qpos[:3], F)
            px, py = -Mw[1] / F[2], Mw[0] / F[2]                        # 床面（z=0）の圧力中心
            self.zmp_mb[k] = px, py
            s = self.sup[k]
            pf = [self.feet[k][i][1] for i in (0, 1)]
            if s == 2:
                e = pf[0][:2] - pf[1][:2]
                a = float(np.clip((np.array([px, py]) - pf[1][:2]) @ e / (e @ e), 0.0, 1.0))
                w = [a, 1 - a]
            else:
                w = [1.0, 0.0] if s == 0 else [0.0, 1.0]
            rest = Mw.copy()
            cop = []
            for i in (0, 1):
                c = np.array([px, py, 0.0]) if s != 2 else np.array([pf[i][0] + (px - (w[0] * pf[0][0] + w[1] * pf[1][0])), pf[i][1] + (py - (w[0] * pf[0][1] + w[1] * pf[1][1])), 0.0])
                cop.append(c)
                rest -= np.cross(c, w[i] * F)
            t = h.copy()
            Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            for i in (0, 1):
                if w[i] < 1e-6:
                    continue
                mujoco.mj_jac(m, d, Jp, Jr, cop[i], rb.foot[i])
                t -= Jp.T @ (w[i] * F) + Jr.T @ (w[i] * np.array([0, 0, rest[2]]))
            tau[k] = t[rb.va]
        m.dof_frictionloss[:] = fric
        self.tau = tau


def plan_stand(rb, T, h=None):
    P = Plan(rb)
    hip = rb.home[2] if h is None else h
    n = int(T / P.dt)
    fx = 0.0
    feet = [(np.eye(3), rb_foot(rb, i)) for i in (0, 1)]
    c = (feet[0][1] + feet[1][1]) / 2
    for _ in range(n):
        P.feet.append(feet), P.arms.append({}), P.zmp.append((c[0] + 0.03, c[1])), P.sup.append(2), P.com.append((c[0] + 0.03, c[1]))
    return P.finish(hip, hip)


def rb_foot(rb, i):
    d = mujoco.MjData(rb.m)
    d.qpos[:] = rb.home
    mujoco.mj_kinematics(rb.m, d)
    return d.xpos[rb.foot[i]].copy()


def plan_squat(rb, h1=0.52, T=5.0, pitch=0.38):
    """立つ → しゃがむ → 立つ。骨盤を前へ傾けながら下げる"""
    P = Plan(rb)
    n = int(T / P.dt)
    feet = [(np.eye(3), rb_foot(rb, i)) for i in (0, 1)]
    c = (feet[0][1] + feet[1][1]) / 2
    h0 = rb.home[2]
    H, TH = [], []
    for k in range(n):
        t = k * P.dt
        s = smooth((t - 0.4) / 1.5) - smooth((t - 2.8) / 1.5)
        H.append(h0 + (h1 - h0) * s), TH.append(pitch * s)
        P.feet.append(feet), P.zmp.append((c[0] + 0.035, 0.0)), P.sup.append(2), P.com.append((c[0] + 0.035, 0.0))
        P.arms.append({f"{q}_shoulder_pitch": 0.21 - 1.4 * s for q in ("left", "right")})
    return finish_pitch(P, H, TH)


def finish_pitch(P, H, TH):
    """骨盤の前傾が変わる動き用"""
    rb, n = P.rb, len(H)
    Q, B = np.zeros((n, rb.m.nu)), np.zeros((n, 3))
    Rs = [ry(a) for a in TH]
    off = np.zeros(2)
    for k in range(n):
        for _ in range(5):
            b = np.array([P.com[k][0] + off[0], P.com[k][1] + off[1], H[k]])
            Q[k] = rb.joints(b, Rs[k], P.feet[k], P.arms[k])
            rb.set_pose(rb.kd, b, Rs[k], Q[k])
            mujoco.mj_kinematics(rb.m, rb.kd)
            mujoco.mj_comPos(rb.m, rb.kd)
            e = np.array(P.com[k]) - rb.kd.subtree_com[0][:2]
            off += e
            if np.abs(e).max() < 2e-5:
                break
        B[k] = b
    P.Q, P.B = Q, B
    P.dQ = np.gradient(Q, P.dt, axis=0)
    P.Rs = Rs
    one = P.Rb = Rs[0]
    sp = rb.set_pose
    it = iter(range(n))
    rb.set_pose = lambda data, base, R, q: sp(data, base, Rs[next(it)], q)      # 逆動力学では時刻ごとの前傾を使う
    try:
        P.feedforward()
    finally:
        rb.set_pose = sp
    return P


def plan_walk(rb, steps=8, L=0.20, T=0.70, ds=0.16, lift=0.055, hip=0.765, y=0.100, turn=0.0):
    """歩く。L = 歩幅（1 歩）、T = 1 歩の時間、ds = 両足が着いている時間、hip = 骨盤の高さ、y = 足の左右位置"""
    P = Plan(rb)
    dt = P.dt
    za = rb.hs
    f0 = [rb_foot(rb, 0), rb_foot(rb, 1)]
    # はじめに足を寄せる（立ち姿勢の ±136 mm → ±y）: その場の 2 歩
    foot = [np.array([0.0, f0[0][1], za]), np.array([0.0, f0[1][1], za])]
    x0 = f0[0][0]
    for f in foot:
        f[0] = x0
    seq = [(0, x0, y), (1, x0, -y)]
    x = x0
    for k in range(steps):
        i = k % 2
        x = x0 + L * (k + 1) if k < steps else x
        seq.append((i, x, y if i == 0 else -y))
    last = seq[-1]
    seq.append((1 - last[0], last[1], -y if last[0] == 0 else y))
    tw = 1.0                                                           # はじめに重心を寄せる時間
    cx = 0.030                                                         # 足首から前へ、足裏の中央寄りに重心を置く
    ev = []
    t = tw
    for s in seq:
        ev.append((t, t + T, s))
        t += T
    Tend = t + 1.2
    n = int(Tend / dt)
    zref = np.zeros((n, 2))
    cur = [foot[0].copy(), foot[1].copy()]
    mid = lambda a, b: np.array([(a[0] + b[0]) / 2 + cx, (a[1] + b[1]) / 2])
    hist = []                                                          # 区間ごとの支持点
    pos = [c.copy() for c in cur]
    knots = [(0.0, mid(pos[0], pos[1])), (tw - ds * 1.5, mid(pos[0], pos[1]))]
    for (ta, tb, (i, xn, yn)) in ev:
        o = 1 - i
        zs = np.array([pos[o][0] + cx, pos[o][1] * 0.97])
        knots += [(ta + ds / 2, zs), (tb - ds / 2, zs)]
        pos[i] = np.array([xn, yn, za])
        hist.append((ta, tb, i, xn, yn))
    e = mid(pos[0], pos[1])
    knots += [(ev[-1][1] + ds, e), (Tend + 5, e)]
    kt = np.array([k[0] for k in knots])
    kz = np.array([k[1] for k in knots])
    tt = np.arange(n) * dt
    for a in (0, 1):
        zref[:, a] = np.interp(tt, kt, kz[:, a])
    start = np.array([foot[0].copy(), foot[1].copy()])
    for k in range(n):
        t = k * dt
        fs = [start[0].copy(), start[1].copy()]
        sup = 2
        prev = [start[0].copy(), start[1].copy()]
        for (ta, tb, i, xn, yn) in hist:
            a, b = ta + ds / 2, tb - ds / 2
            tgt = np.array([xn, yn, za])
            if t >= b:
                prev[i] = tgt
                continue
            if t > a:
                s = (t - a) / (b - a)
                h = smooth((s - 0.08) / 0.84)
                q = prev[i] + (tgt - prev[i]) * h
                q[2] = za + lift * (math.sin(math.pi * min(max(s, 0), 1)) ** 2)
                fs = [prev[0].copy(), prev[1].copy()]
                fs[i] = q
                sup = 1 - i
                break
            break
        if sup == 2:
            fs = [prev[0].copy(), prev[1].copy()]
        P.feet.append([(np.eye(3), fs[0]), (np.eye(3), fs[1])])
        P.sup.append(sup)
    zc = 0.75
    cx_, cy_ = preview(zref[:, 0], zc, dt, zref[0, 0]), preview(zref[:, 1], zc, dt, zref[0, 1])
    P.zmp = [tuple(z) for z in zref]
    P.com = [(a[0], b[0]) for a, b in zip(cx_, cy_)]
    # 腕の振り（左右の足の前後差に合わせる）と、骨盤の高さ
    sw = []
    for k in range(n):
        dx = (P.feet[k][0][1][0] - P.feet[k][1][1][0]) / max(L * 2, 1e-6)
        sw.append(dx * min(1.0, L / 0.2))
    ker = np.hanning(61)
    sw = np.convolve(np.pad(sw, 30, "edge"), ker / ker.sum(), "valid")
    P.arms = [{"left_shoulder_pitch": 0.21 + 0.45 * a, "right_shoulder_pitch": 0.21 - 0.45 * a} for a in sw]
    H = [rb.home[2] + (hip - rb.home[2]) * smooth(k * dt / tw) for k in range(n)]
    P.finish(zc, np.array(H))
    # 体の各部の動きを入れた ZMP と、目標の ZMP の差を、もう一度予見制御で直す（動力学フィルタ）
    for _ in range(2):
        dz = zref - P.zmp_mb
        for a in (0, 1):
            dz[:, a] = np.convolve(np.pad(dz[:, a], 6, "edge"), np.hanning(15)[1:-1] / np.hanning(15).sum(), "valid")
        c = np.array(P.com)
        for a in (0, 1):
            c[:, a] += preview(dz[:, a], zc, dt, 0.0)[:, 0]
        P.com = [tuple(v) for v in c]
        P.finish(zc, np.array(H))
    P.info = dict(steps=steps, L=L, T=T, speed=L / T, dist=x - x0, t0=tw + 2 * T, t1=tw + (2 + steps) * T)
    return P


# ------------------------------------------------------------ 実行
def run(rb, P, push=None, frames=None, cam=None, kx=(2.6, 2.6), log=True):
    """目標を追いかける。push = (時刻, 長さ, 力 [x, y, z] N)（胴体を押す）"""
    m, d = rb.m, rb.d
    mujoco.mj_resetData(m, d)
    rb.set_pose(d, P.B[0] + [0, 0, 0.0005], getattr(P, "Rs", [P.Rb])[0], P.Q[0])
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    n = int((len(P.Q) - 1) * P.dt / dt)
    w0 = math.sqrt(G / 0.75)
    L = dict(t=[], tau=[], dq=[], com=[], ref=[], rp=[], z=[], grf=[])
    ix = {j: [rb.idx[f"{s}_{j}"] for s in ("left", "right")] for j in LEG}
    cref = np.array(P.com)
    dc = np.gradient(cref, P.dt, axis=0)
    ren = None
    integ = np.zeros(2)
    for k in range(n):
        t = k * dt
        u = t / P.dt
        i = min(int(u), len(P.Q) - 2)
        f = u - i
        q, dq, tau = P.Q[i] * (1 - f) + P.Q[i + 1] * f, P.dQ[i] * (1 - f) + P.dQ[i + 1] * f, P.tau[i] * (1 - f) + P.tau[i + 1] * f
        # 重心（DCM）のずれ → 床の圧力中心を動かす → 足首のトルク。体の傾き → 支持脚の股で戻す
        com, vel = d.subtree_com[0][:2], d.subtree_linvel[0][:2]
        e = (com - cref[i]) + (vel - dc[i]) / w0
        dp = np.clip(np.array(kx) * e, -0.07, 0.07)
        R = d.xmat[rb.pelvis].reshape(3, 3)
        Rr = P.Rs[i] if hasattr(P, "Rs") else P.Rb
        E = Rr.T @ R
        er, ep = math.atan2(E[2, 1], E[2, 2]), math.asin(max(-1, min(1, -E[2, 0])))
        om = d.qvel[3:6]
        s = P.sup[i]
        Fz = rb.mass * G
        w = [0.5, 0.5] if s == 2 else ([1.0, 0.0] if s == 0 else [0.0, 1.0])
        if s == 2:
            pf = [P.feet[i][0][1], P.feet[i][1][1]]
            ee = pf[0][:2] - pf[1][:2]
            a = float(np.clip((np.array(P.zmp[i]) - pf[1][:2]) @ ee / (ee @ ee), 0, 1))
            w = [a, 1 - a]
        tf = tau.copy()
        for j in (0, 1):
            tf[ix["ankle_pitch"][j]] += w[j] * Fz * dp[0]                # 圧力中心を前へ → 足首ピッチ +（つま先で押す）
            tf[ix["ankle_roll"][j]] += -w[j] * Fz * dp[1]
            tf[ix["hip_pitch"][j]] += w[j] * (250 * ep + 25 * om[1])       # 体の前傾を支持脚の股で戻す
            tf[ix["hip_roll"][j]] += w[j] * (250 * er + 25 * om[0])
        d.ctrl[:] = q + (rb.kv * dq + tf) / rb.kp
        d.xfrc_applied[:] = 0
        if push and push[0] <= t < push[0] + push[1]:
            d.xfrc_applied[rb.torso, :3] = push[2]
        mujoco.mj_step(m, d)
        mujoco.mj_subtreeVel(m, d)
        if k % 2 == 0:
            L["t"].append(t), L["tau"].append(d.actuator_force.copy()), L["dq"].append(d.qvel[rb.va].copy()), L["com"].append(d.subtree_com[0].copy()), L["ref"].append(cref[i].copy())
            L["rp"].append((math.degrees(er), math.degrees(ep))), L["z"].append(d.qpos[2])
        if frames is not None and t >= len(frames["img"]) / frames["fps"]:
            if ren is None:
                ren = mujoco.Renderer(m, frames["size"][1], frames["size"][0])
                c = mujoco.MjvCamera()
                c.distance, c.azimuth, c.elevation = frames.get("cam", (2.9, 130, -10))
            c.lookat[:] = (d.qpos[0], 0.0, 0.80)
            ren.update_scene(d, camera=c)
            frames["img"].append(ren.render().copy())
        if d.qpos[2] < 0.35 or d.xmat[rb.pelvis][8] < 0.5:
            break
    if ren is not None:
        ren.close()
    return {k: np.array(v) for k, v in L.items()} | {"fell": bool(d.qpos[2] < 0.45 or d.xmat[rb.pelvis][8] < 0.7), "T": t}


def tn_limit(spec, w):
    """T–N 曲線: その速度で出せるトルク"""
    pk, _, w0, *_, wc = spec
    return np.where(np.abs(w) <= wc, pk, pk * np.clip((w0 - np.abs(w)) / (w0 - wc), 0, 1))


def motor_table(rb, L, t0=0.0, t1=1e9):
    """関節の種類ごとに、最大トルク・実効値・最大速度・T–N 曲線に対する余裕"""
    s = (L["t"] >= t0) & (L["t"] <= t1)
    rows = {}
    for i, n in enumerate(rb.act):
        k = n.split("_", 1)[1] if n.startswith(("left", "right")) else n
        if k not in MOTOR:
            continue
        sp = SPEC[MOTOR[k]]
        ta, w = L["tau"][s, i], L["dq"][s, i]
        r = dict(peak=np.abs(ta).max(), rms=math.sqrt(np.mean(ta ** 2)), w=np.abs(w).max(), tn=float(np.max(np.abs(ta) / np.maximum(tn_limit(sp, w), 1e-6))),
                 cu=float(np.mean(1.5 * sp[4] * (ta / sp[3]) ** 2)), mech=float(np.mean(np.maximum(ta * w, 0))), net=float(np.mean(ta * w)))
        q = rows.setdefault(k, r)
        if q is not r:
            rows[k] = {a: max(q[a], r[a]) if a not in ("cu", "mech", "net") else q[a] + r[a] for a in r}
    return rows


def show(rows):
    out = ["    関節               モーター  最大 N·m（ピーク比）  実効値 N·m（定格比）  最大速度 rad/s  T–N 曲線の使用率"]
    for k, r in rows.items():
        sp = SPEC[MOTOR[k]]
        out.append(f"    {k:18s} {MOTOR[k]}   {r['peak']:6.1f} ({r['peak'] / sp[0]:4.0%})        {r['rms']:5.1f} ({r['rms'] / sp[1]:4.0%})          {r['w']:5.1f}          {r['tn']:4.0%}")
    return "\n".join(out)


def plot_walk(rb, P, L, path):
    """歩行の図: 上から見た重心と足の置き場所、左右の脚の関節トルク"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager as fm
    except ImportError:
        return False
    jp = [f.name for f in fm.fontManager.ttflist if f.name in ("Noto Sans CJK JP", "Noto Sans JP", "IPAGothic", "Yu Gothic", "Meiryo", "Hiragino Sans")]
    if jp:
        plt.rcParams["font.family"] = sorted(jp, key=lambda n: "Noto" not in n)[0]
    plt.rcParams["axes.unicode_minus"] = False
    INK, SUB, GRID, C1, C2 = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
    JP = {"hip_pitch": "股ピッチ", "hip_roll": "股ロール", "hip_yaw": "股ヨー", "knee": "ひざ", "ankle_pitch": "足首ピッチ", "ankle_roll": "足首ロール"}
    fig = plt.figure(figsize=(14, 10), facecolor="white")
    gs = fig.add_gridspec(3, 3, height_ratios=[0.8, 1, 1], hspace=0.42, wspace=0.18, left=0.055, right=0.985, top=0.93, bottom=0.06)

    def clean(a):
        for k in ("top", "right"):
            a.spines[k].set_visible(False)
        for k in ("left", "bottom"):
            a.spines[k].set_color("#bdbdbd")
        a.grid(color=GRID, lw=1)
        a.set_axisbelow(True)
        a.tick_params(colors=SUB, labelsize=10, length=0)
    a = fig.add_subplot(gs[0, :])
    seen = []
    for k, ft in enumerate(P.feet):                                    # 着いている足の置き場所
        for i in (0, 1):
            if P.sup[k] in (i, 2) and not any(abs(ft[i][1][0] - x) + abs(ft[i][1][1] - y) < 1e-4 for x, y in seen):
                x, y = ft[i][1][:2]
                seen.append((x, y))
                a.add_patch(plt.Rectangle((x - 0.064, y - 0.043), 0.202, 0.086, fc="#efefef", ec="#bdbdbd", lw=1, zorder=1))
    z = P.zmp_mb
    a.plot(z[:, 0], z[:, 1], color=C2, lw=2, label="床の圧力中心（計画）", zorder=3)
    a.plot(L["com"][:, 0], L["com"][:, 1], color=C1, lw=2, label="重心（シミュレーション）", zorder=4)
    a.set_aspect("equal")
    a.set_xlabel("前 → m", color=SUB), a.set_ylabel("左 → m", color=SUB)
    a.set_title(f"上から見た軌道（四角 = 足裏。1 歩 {P.info['L'] * 100:.0f} cm・{P.info['T']:.2f} 秒 = {P.info['speed']:.2f} m/s）", loc="left", fontsize=13, color=INK)
    a.legend(loc="lower left", bbox_to_anchor=(0.62, 1.0), ncol=2, frameon=False, fontsize=11, labelcolor=INK)
    clean(a)
    for n, j in enumerate(LEG):
        a = fig.add_subplot(gs[1 + n // 3, n % 3])
        sp = SPEC[MOTOR[j]]
        for sgn in (-1, 1):
            a.axhline(sgn * sp[1], color=SUB, lw=1.5, ls=(0, (6, 4)), zorder=2)
        for side, c in (("left", C1), ("right", C2)):
            a.plot(L["t"], L["tau"][:, rb.idx[f"{side}_{j}"]], color=c, lw=1.4, label={"left": "左脚", "right": "右脚"}[side], zorder=3)
        a.set_xlim(0, L["t"][-1]), a.set_ylim(-sp[0], sp[0])
        a.text(L["t"][-1], sp[1] + 0.035 * sp[0], f"定格 {sp[1]:g}", ha="right", va="bottom", fontsize=9.5, color=SUB, bbox=dict(fc="white", ec="none", pad=1), zorder=4)
        a.set_title(f"{JP[j]}（{MOTOR[j]}、縦軸の端 = ピーク {sp[0]:g} N·m）", loc="left", fontsize=11.5, color=INK)
        if n % 3 == 0:
            a.set_ylabel("トルク N·m", color=SUB)
        if n >= 3:
            a.set_xlabel("時間 秒", color=SUB)
        if n == 0:
            a.legend(loc="lower left", ncol=2, frameon=False, fontsize=11, labelcolor=INK)
        clean(a)
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default=str(Path(__file__).resolve().parent / "scene.xml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--only", default=None, help="stand / squat / push / walk")
    ap.add_argument("--step", type=float, default=0.22)
    ap.add_argument("--time", type=float, default=0.70)
    ap.add_argument("--steps", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out or Path(a.scene).parent)
    rb = Robot(a.scene)
    txt = [f"MuJoCo {mujoco.__version__} / 質量 {rb.mass:.2f} kg / 重力補償と ZMP 予見制御（学習なし）"]
    print(txt[0])
    res, ok = {}, True

    def say(s):
        print(s, flush=True)
        txt.append(s)
    todo = [a.only] if a.only else ["stand", "squat", "push", "walk"]
    if "stand" in todo:
        L = run(rb, plan_stand(rb, 4.0))
        good = not L["fell"] and np.abs(L["rp"]).max() < 2
        ok &= good
        res["stand"] = L
        say(f"[{'OK' if good else 'NG'}] 立つ 4 秒: 骨盤の高さ {L['z'][-1] * 1000:.0f} mm、傾き最大 {np.abs(L['rp']).max():.2f}°")
    if "squat" in todo:
        L = run(rb, plan_squat(rb))
        good = not L["fell"] and np.abs(L["rp"]).max() < 4 and abs(L["z"][-1] - rb.home[2]) < 0.02
        ok &= good
        res["squat"] = L
        say(f"[{'OK' if good else 'NG'}] しゃがんで立つ（股の高さ {L['z'].min() * 1000:.0f} mm まで）: 傾きのずれ最大 {np.abs(L['rp']).max():.1f}°")
        say(show({k: v for k, v in motor_table(rb, L).items() if k in LEG}))
    if "push" in todo:
        for nm, F in (("前から", (-1, 0, 0)), ("後ろから", (1, 0, 0)), ("横から", (0, 1, 0))):
            best = 0
            for J in (5, 8, 11, 14, 17, 20, 24, 28):
                L = run(rb, plan_stand(rb, 3.0), push=(0.5, 0.1, tuple(np.array(F) * J / 0.1)))
                if L["fell"]:
                    break
                best = J
            ok &= best >= 5
            say(f"[{'OK' if best >= 5 else 'NG'}] 立ったまま胴体を{nm} 0.1 秒押す: {best} N·s（{best / 0.1:.0f} N）まで足を動かさずに耐える")
    if "walk" in todo:
        P = plan_walk(rb, a.steps, a.step, a.time)
        fr = dict(img=[], fps=25, size=(960, 720), cam=(2.6, 125, -8)) if a.video else None
        L = run(rb, P, frames=fr)
        d = L["com"][-1, 0] - L["com"][0, 0]
        good = not L["fell"] and abs(d - P.info["dist"]) < 0.08
        ok &= good
        res["walk"] = L
        T = motor_table(rb, L, P.info["t0"], P.info["t1"])
        cu, me = sum(r["cu"] for r in T.values()), sum(r["mech"] for r in T.values())
        Pw = cu + me / 0.9
        say(f"[{'OK' if good else 'NG'}] 歩く: 歩幅 {a.step * 100:.0f} cm × {a.steps} 歩、1 歩 {a.time:.2f} 秒（{a.step / a.time:.2f} m/s）→ 進んだ距離 {d:.2f} m（計画 {P.info['dist']:.2f} m）、傾き最大 {np.abs(L['rp']).max():.1f}°、"
            f"重心の横ずれ最大 {np.abs(L['com'][:, 1] - L['ref'][:, 1]).max() * 1000:.0f} mm")
        say(show(T))
        say(f"    モーターの平均電力: 銅損 {cu:.0f} W ＋ 機械出力 {me:.0f} W ÷ 0.9 ＝ 約 {Pw:.0f} W（待機電力は別）")
        if fr:
            import subprocess
            import tempfile
            from PIL import Image
            with tempfile.TemporaryDirectory() as td:
                for k, im in enumerate(fr["img"]):
                    Image.fromarray(im).save(f"{td}/{k:05d}.png")
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fr["fps"]), "-i", f"{td}/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / "sim_walk.mp4")], check=True)
            say("    動画 sim_walk.mp4")
        if plot_walk(rb, P, L, out / "sim_check.png"):
            say("    図 sim_check.png")
        np.savez_compressed(out / "sim_walk.npz", **{k: v for k, v in L.items() if isinstance(v, np.ndarray)}, act=np.array(rb.act), zref=np.array(P.zmp), zmb=P.zmp_mb)
    say("すべて合格" if ok else "不合格あり")
    (out / "sim_check.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    return res, ok


if __name__ == "__main__":
    raise SystemExit(0 if main()[1] else 1)
