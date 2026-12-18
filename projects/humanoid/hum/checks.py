"""独自の検査: 寸法・重心・関節トルク・軸受・組立の経路・強度・電源・印刷量。"""
from .base import *                     # noqa: F401,F403
from .base import math, np
from .arm import ARM_J, arm_frames
from .body import A as POSES, H_STAND, HIP_H0, LIMITS, arms, layout, stance
from .head import HEAD_J, head_frames
from .hw import MOT
from .kit import K02, K04, K06
from .leg import LEG_J, leg_frames
from .torso import z_top

GRAV = 9.81
JOINT_MOTOR = {"hip_pitch": "RS04", "hip_roll": "RS04", "hip_yaw": "RS03", "knee": "RS04", "ankle_pitch": "RS03", "ankle_roll": "RS02", "waist": "RS03",
               "sh_pitch": "RS06", "sh_roll": "RS06", "sh_yaw": "RS02", "elbow": "RS02", "wrist": "RS05"}
# 止まったままで出せる時間の目安 [(トルク N·m, 秒)]（RobStride 公式の過負荷曲線の読み取り）
OVERLOAD = {"RS04": [(120, 1), (100, 1.5), (80, 6), (70, 10), (60, 33), (50, 74), (40, 130), (28.5, 1e9)], "RS03": [(60, 1), (50, 4), (40, 9), (30, 25), (20, 190), (13, 1e9)],
            "RS06": [(36, 1), (25, 5), (20, 11), (17, 15), (11, 200), (8, 1e9)], "RS02": [(17, 6), (15, 10), (11, 40), (7, 867), (6, 1e9)], "RS05": [(5.5, 1), (1.6, 1e9)]}
JP = {"hip_pitch": "股ピッチ", "hip_roll": "股ロール", "hip_yaw": "股ヨー", "knee": "ひざ", "ankle_pitch": "足首ピッチ", "ankle_roll": "足首ロール", "waist": "腰ヨー",
      "sh_pitch": "肩ピッチ", "sh_roll": "肩ロール", "sh_yaw": "肩ヨー", "elbow": "ひじ", "wrist": "手首"}


def hold_time(mot, tau):
    """そのトルクで止まったまま出せる時間の目安 [秒]"""
    T_ = OVERLOAD[mot]
    tau = abs(tau)
    if tau > T_[0][0]:
        return 0.0
    if tau <= T_[-1][0]:
        return 1e9
    for (a, ta), (b, tb) in zip(T_, T_[1:]):
        if b <= tau <= a:
            if tb > 1e8:
                return ta * (a - b) / max(tau - b, 1e-3) if tau > b else 1e9
            f = (a - tau) / (a - b)
            return math.exp(math.log(ta) * (1 - f) + math.log(tb) * f)
    return 0.0


def fmt_time(t):
    return "連続" if t > 3600 else (f"{t / 60:.0f} 分" if t > 120 else f"{t:.0f} 秒")


# ------------------------------------------------------------ 力学の下ごしらえ
def base_M(pose):
    x, z, b = pose.get("B", (0.0, 0.0, 0.0))
    return T(x, 0, z) @ Ry(b)


def link_masses(ctx, pose):
    """[(グループ, 質量 kg, 重心 mm)]（床座標）"""
    out = []
    for i in ctx.layout(pose):
        m = ctx.part_mass.get(i.part, 0.0)
        if m > 0:
            out.append((i.group, m / 1000.0, apply(i.M, [ctx.part_centroid[i.part]])[0]))
    return out


def joint_axes(p, pose):
    """関節名 → (軸の点, 軸の向き, その関節より先のグループ名の集合)"""
    B = base_M(pose)
    W = B @ Rz(pose.get("W", 0.0))
    out = {}
    S = S_Y
    for s in ("L", "R"):
        q = pose.get(s + "L", (0,) * 6)
        ql = q if s == "L" else (q[0], -q[1], -q[2], q[3], q[4], -q[5])
        F = leg_frames(p, ql)
        ax = ((0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 0), (1, 0, 0))
        for k, j in enumerate(LEG_J):
            M = B @ (F[k + 1] if s == "L" else S @ F[k + 1] @ S)
            G = {f"{s}{n}" for n in range(k + 1, 7)} | ({f"{s}crank", f"{s}rod"} if k < 4 else set())
            out[f"{s}_{j}"] = (M[:3, 3], M[:3, :3] @ np.array(ax[k], float), G)
        qa = pose.get(s + "A", (0,) * 6)
        qb = qa if s == "L" else (qa[0], -qa[1], -qa[2], qa[3], -qa[4], qa[5])
        A_ = arm_frames(p, qb)
        axa = ((0, 1, 0), (1, 0, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1))
        for k, j in enumerate(ARM_J[:5]):
            M = W @ (A_[k + 1] if s == "L" else S @ A_[k + 1] @ S)
            out[f"{s}_{j}"] = (M[:3, 3], M[:3, :3] @ np.array(axa[k], float), {f"{s}a{n}" for n in range(k + 1, 7)})
    return out


def sole_poly(p, pose, s):
    """足裏の輪郭（床座標の x, y）と高さ"""
    q = pose.get(s + "L", (0,) * 6)
    ql = q if s == "L" else (q[0], -q[1], -q[2], q[3], q[4], -q[5])
    F = leg_frames(p, ql)[6]
    M = base_M(pose) @ (F if s == "L" else S_Y @ F @ S_Y)
    w, xf, xb, zb = p.foot_w / 2, p.foot_front, -p.foot_back, -p.ank_h
    P = [(xb, -w + 22), (xb + 34, -w), (xf - 62, -w), (xf, -w + 34), (xf, w - 34), (xf - 62, w), (xb + 34, w), (xb, w - 22)]
    return apply(M, [(x, y, zb) for x, y in P])


def torques(ctx, pose, support, load=()):
    """静止したときの関節トルク [N·m]。support = "L" / "R" / "LR"。load = [(グループ, kg, 点 mm)] の追加の荷重"""
    p = ctx.p
    LM = link_masses(ctx, pose) + [(g, m, np.asarray(c, float)) for g, m, c in load]
    M = sum(m for _, m, _ in LM)
    com = sum(m * c for _, m, c in LM) / M
    F = {}
    if len(support) == 1:
        F[support] = (np.array([com[0], com[1], 0.0]), M * GRAV)
    else:
        c = {s: sole_poly(p, pose, s).mean(0) for s in "LR"}
        t = (com[1] - c["R"][1]) / (c["L"][1] - c["R"][1])
        F["L"] = (np.array([com[0], c["L"][1], 0.0]), M * GRAV * t)
        F["R"] = (np.array([com[0], c["R"][1], 0.0]), M * GRAV * (1 - t))
    out = {}
    for j, (pt, ax, G) in joint_axes(p, pose).items():
        mom = np.zeros(3)
        for g, m, c in LM:
            if g in G:
                mom += np.cross((c - pt) / 1000.0, [0, 0, -m * GRAV])
        s = j[0]
        if j[2:] in LEG_J and s in F:
            q, f = F[s]
            mom += np.cross((q - pt) / 1000.0, [0, 0, f])
        out[j] = float(mom @ ax)
    return out, M, com


def side_moment(ctx, pose, support, joint, pt):
    """関節 joint より先の荷重が、点 pt に作る曲げモーメントの大きさ [N·m]（軸まわりの成分 = 関節トルクを除く）"""
    p = ctx.p
    LM = link_masses(ctx, pose)
    M = sum(m for _, m, _ in LM)
    com = sum(m * c for _, m, c in LM) / M
    _, ax, G = joint_axes(p, pose)[joint]
    mom = np.zeros(3)
    for g, m, c in LM:
        if g in G:
            mom += np.cross((c - pt) / 1000.0, [0, 0, -m * GRAV])
    if joint[0] == support and joint[2:] in LEG_J:
        mom += np.cross((np.array([com[0], com[1], 0.0]) - pt) / 1000.0, [0, 0, M * GRAV])
    return float(np.linalg.norm(mom - ax * (mom @ ax)))


def one_leg(ctx, off=10.0):
    """右足だけで立つ姿勢。重心が右足の中心より off mm だけ内側に来るように、体を右へ寄せる"""

    p = ctx.p
    lo, hi = -30.0, 90.0
    for _ in range(22):
        y0 = (lo + hi) / 2                                          # 右足の中心から骨盤の中心までの距離（左右）
        pose = {**POSES["stand"], "RL": stance(p, H_STAND, 4.0, -p.hip_y + y0, side="R"), "LL": (-35, 2, 0, 70, -35, 0)}
        LM = link_masses(ctx, pose)
        cy = sum(m * c[1] for _, m, c in LM) / sum(m for _, m, _ in LM)
        fy = sole_poly(p, pose, "R").mean(0)[1]
        if cy - fy > off:
            hi = y0
        else:
            lo = y0
    return pose


def poly_margin(pt, pts):
    """点から多角形（凸包）の縁までの距離。内側なら +"""
    from shapely.geometry import MultiPoint, Point
    H = MultiPoint([tuple(q[:2]) for q in pts]).convex_hull
    P = Point(*pt[:2])
    return (1 if H.contains(P) else -1) * H.exterior.distance(P)


# ------------------------------------------------------------ 検査
@project.check("全体の寸法")
def check_size(ctx):
    p = ctx.p
    I = ctx.layout("straight")
    from kenzu.geom import to_mesh
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for i in I:
        if ctx.project.parts[i.part].kind in ("zone", "mass"):
            continue
        v = apply(i.M, to_mesh(ctx.shapes[i.part], tol=0.5, ang=0.5).vertices)
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
    h = hi[2] - lo[2]
    arm = p.L_uarm + p.L_farm + 140.0
    rows = [["項目", "値 mm"], ["全高（脚を伸ばしたとき）", f"{h:.0f}"], ["立ち姿勢の全高", f"{h - (HIP_H0 - H_STAND):.0f}"], ["股の高さ", f"{HIP_H0:.0f}"], ["肩の高さ", f"{HIP_H0 + p.sh_z:.0f}"],
            ["肩の中心の間隔", f"{2 * p.arm_y:.0f}"], ["脚の付け根の間隔", f"{2 * p.hip_y:.0f}"], ["太もも / すね", f"{p.L_thigh:.0f} / {p.L_shank:.0f}"], ["上腕 / 前腕 / 手", f"{p.L_uarm:.0f} / {p.L_farm:.0f} / 140"],
            ["肩から指先まで", f"{arm:.0f}"], ["足の長さ × 幅", f"{p.foot_front + p.foot_back:.0f} × {p.foot_w:.0f}"]]
    return {"ok": 1560 <= h <= 1640, "table": rows, "summary": f"全高 {h:.0f} mm（目標 1600 ± 40）、肩の高さ {HIP_H0 + p.sh_z:.0f} mm、肩から指先まで {arm:.0f} mm"}


@project.check("重心と支持")
def check_com(ctx):
    p = ctx.p
    rows, ok = [["姿勢", "質量 kg", "重心 (x, y, 高さ) mm", "支え", "支持多角形の内側 mm", "判定"]], True
    for name, sup, need in (("stand", "LR", 40), ("squat", "LR", 30), ("deep_squat", "LR", 25), ("hold_box", "LR", 30)):
        pose = POSES[name]
        LM = link_masses(ctx, pose)
        M = sum(m for _, m, _ in LM)
        com = sum(m * c for _, m, c in LM) / M
        pts = np.vstack([sole_poly(p, pose, s) for s in sup])
        flat = float(np.ptp(pts[:, 2]))
        mg = poly_margin(com, pts)
        good = mg > need and flat < 0.5 and abs(pts[:, 2].mean()) < 0.5
        ok &= good
        rows.append([f"{name}（{pose['_desc']}）", f"{M:.1f}", f"({com[0]:.0f}, {com[1]:.0f}, {com[2]:.0f})", "両足" if sup == "LR" else sup, f"{mg:.0f}", "OK" if good else "NG"])
        if name == "stand":
            M0, c0 = M, com
    return {"ok": ok, "table": rows, "summary": f"総質量 {M0:.1f} kg、立ち姿勢の重心は足首から前へ {c0[0]:.0f} mm・高さ {c0[2]:.0f} mm。どの姿勢も足裏が床に平らに着き、重心は足裏の縁から 25 mm 以上内側"}


@project.check("関節トルク（静止）")
def check_torque(ctx):
    p = ctx.p
    cases = [("立つ", "stand", "LR", (), 1.0), ("しゃがむ（股 540mm）", "squat", "LR", (), 1.0), ("深くしゃがむ（股 476mm）", "deep_squat", "LR", (), 1.0)]
    one = one_leg(ctx)
    cases.append(("右足だけで立つ", one, "R", (), 1.0))
    cases.append(("右足だけで立つ ×1.6（歩行の衝撃の見込み）", one, "R", (), 1.6))
    hold = {**POSES["stand"], **arms((-80, 8, 0, -10, 0, 10))}
    rows = [["状況", "関節", "トルク N·m", "モーター", "定格比", "ピーク比", "そのまま止まれる時間"]]
    ok, worst = True, {}
    for label, pose, sup, load, k in cases:
        pose = POSES[pose] if isinstance(pose, str) else pose
        tq, M, com = torques(ctx, pose, sup, load)
        best = {}
        for j, t in tq.items():
            kind = j[2:]
            if abs(t) * k > best.get(kind, (0, ""))[0]:
                best[kind] = (abs(t) * k, j)
        for kind in LEG_J:
            t, j = best.get(kind, (0, ""))
            m = MOT[JOINT_MOTOR[kind]]
            ht = hold_time(m.key, t)
            worst[kind] = max(worst.get(kind, 0), t / m.peak)
            good = t < 0.9 * m.peak
            ok &= good
            if t > 0.15 * m.rated:
                rows.append([label, JP[kind], f"{t:.1f}", m.key, f"{t / m.rated:.0%}", f"{t / m.peak:.0%}", fmt_time(ht)])
    # 腕: まっすぐ前へ伸ばして持つ
    for kg in (0.0, 2.0):
        pose = hold
        B = base_M(pose)
        G = []
        for s in "LR":
            qa = pose[s + "A"]
            qb = qa if s == "L" else (qa[0], -qa[1], -qa[2], qa[3], -qa[4], qa[5])
            F = arm_frames(p, qb)[5]
            pt = apply(B @ (F if s == "L" else S_Y @ F @ S_Y), [(0, 0, -110.0)])[0]
            G.append((f"{s}a5", kg, pt))
        tq, _, _ = torques(ctx, pose, "LR", G if kg else ())
        for kind in ("sh_pitch", "sh_roll", "elbow"):
            t = max(abs(tq["L_" + kind]), abs(tq["R_" + kind]))
            m = MOT[JOINT_MOTOR[kind]]
            worst[kind] = max(worst.get(kind, 0), t / m.peak)
            ok &= t < 0.9 * m.peak
            if t > 0.15 * m.rated:
                rows.append([f"腕を前へ伸ばす（片手 {kg:.0f} kg）", JP[kind], f"{t:.1f}", m.key, f"{t / m.rated:.0%}", f"{t / m.peak:.0%}", fmt_time(hold_time(m.key, t))])
    w = max(worst, key=worst.get)
    W = sum(m for _, m, _ in link_masses(ctx, "stand")) * GRAV
    zr, zp = MOT["RS02"].peak / W * 1000, MOT["RS03"].peak / W * 1000
    return {"ok": ok, "table": rows, "details": [f"足首ロールのピークで支えられる圧力中心のずれは ±{zr:.0f} mm（足の半幅 {p.foot_w / 2:.0f} mm）、足首ピッチは ±{zp:.0f} mm（つま先まで {p.foot_front:.0f} mm）。どちらも足裏の端まで使い切れる大きさ"], "summary": f"静止と、片足立ちに衝撃 1.6 倍を見込んだ場合で、いちばんきついのは{JP[w]}のピークの {worst[w]:.0%}（上限 90% で判定）。"
            "しゃがんだまま・腕を伸ばしたままの保持は時間制限あり（表の右端）"}


@project.check("軸受と締結の荷重")
def check_bearing(ctx):
    """いちばん荷重のかかる軸受・ロッド・ピンの余裕（公称の静的値と比べる）"""
    p = ctx.p
    M = sum(m for _, m, _ in link_masses(ctx, "stand"))
    W = M * GRAV
    F1 = 2.5 * W                                                    # 着地の衝撃で片脚に体重の 2.5 倍
    tauk = MOT["RS04"].peak
    rows = [["場所", "荷重 N（見込み）", "許容 N（基本静定格など）", "余裕", "根拠"]]
    ok = True

    def add(n, f, c, why):
        nonlocal ok
        s = c / f
        ok &= s > 1.3
        rows.append([n, f"{f:.0f}", f"{c:.0f}", f"{s:.1f} 倍", why])
    add("ひざ・股ロールの軸受 6806", F1 / 2 + 300, 2900, "片脚の衝撃の半分＋横荷重。6806ZZ の基本静定格 約 2.9 kN")
    add("股ヨーの軸受 6812（上下方向）", F1, 0.3 * 10600, "体重の 2.5 倍が軸方向にかかる。6812ZZ の静定格 約 10.6 kN の 3 割まで")
    add("足首ピッチの軸受 6001 ×2", (F1 + 60 / 0.045) / 2, 2370, "体重の 2.5 倍＋ロッドの力。6001ZZ の静定格 約 2.37 kN")
    add("足首のロッドと M8（ロッドエンド PHS8）", 60 / 0.045, 5000, "RS03 のピーク 60 N·m ÷ 45 mm。PHS8 の静定格は型番で 5 kN 以上のものを使う")
    add("足首のショルダーボルト Φ12 の曲げ（許容応力 300 MPa）", F1 * 0.5 * 11 / (math.pi * 12 ** 3 / 32) , 300, "支点の間 11 mm の曲げ応力 MPa")
    # 片持ちの関節: モーターの出力軸受だけで受ける曲げ（許容値が取扱説明書にないので判定しない）
    one = one_leg(ctx)
    B = base_M(one)
    yb = 55.7 - 20.0                                                 # 股ピッチの RS04 の出力軸受の位置（フランジの面から 20 mm 奥と見込む）
    m1 = side_moment(ctx, one, "R", "R_hip_pitch", apply(B, [(0, -yb, 0)])[0])
    m2 = F1 * (p.hip_y - yb) / 1000.0
    det = [f"股ピッチの RS04 は片持ち。出力軸受にかかる曲げは、片足立ちで約 {m1:.0f} N·m、まっすぐな脚で体重の 2.5 倍の着地をすると約 {m2:.0f} N·m。RobStride の取扱説明書に許容値がないので、走る・跳ぶ使い方をする前にメーカーへ確認してください",
           f"肩ピッチ（RS06）・肩ヨー（RS02）・手首（RS05）も片持ち。肩ヨーの出力軸受には、ひじのトルク（最大 {MOT['RS02'].peak:.0f} N·m）と同じ大きさの曲げがかかる"]
    return {"ok": ok, "table": rows, "details": det, "summary": f"着地で片脚に体重の 2.5 倍（{F1:.0f} N）を見込んでも、軸受・ロッド・ピンは 1.3 倍以上の余裕"}


def _bending(poly, wall=2.0, core=0.4):
    """断面係数 [mm³]（x 軸まわり, y 軸まわり）。外壁 wall mm ＋ 中身は剛性 core 倍とみなす"""
    def second(g):
        A = Sx = Sy = Ixx = Iyy = 0.0
        for pg in (g.geoms if hasattr(g, "geoms") else [g]):
            if pg.is_empty or pg.geom_type != "Polygon":
                continue
            for ring, sgn in [(pg.exterior, 1)] + [(h, -1) for h in pg.interiors]:
                c = np.array(ring.coords)
                x, y, X, Y = c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1]
                k = x * Y - X * y
                s = sgn * np.sign(k.sum() / 2)
                A += s * k.sum() / 2
                Sx += s * ((x + X) * k).sum() / 6
                Sy += s * ((y + Y) * k).sum() / 6
                Iyy += s * ((x * x + x * X + X * X) * k).sum() / 12
                Ixx += s * ((y * y + y * Y + Y * Y) * k).sum() / 12
        return np.array([A, Sx, Sy, Ixx, Iyy])
    v = second(poly) - (1 - core) * second(poly.buffer(-wall))
    cx, cy = v[1] / v[0], v[2] / v[0]
    Ixx, Iyy = v[3] - v[0] * cy ** 2, v[4] - v[0] * cx ** 2
    x0, y0, x1, y1 = poly.bounds
    return v[0], Ixx / max(y1 - cy, cy - y0), Iyy / max(x1 - cx, cx - x0)


@project.check("層の向きの強さの目安")
def check_strength(ctx):
    """筒状の部品は層が脚・腕に直角に重なる（はがれる向きに力がかかる）ので、はりの式で曲げ応力を見積もる"""
    from kenzu.geom import section_z, to_mesh
    p = ctx.p
    limit = 16.0                                                    # MPa。PAHT-CF の層間の曲げ強さ 吸湿時 49 MPa（Bambu Lab のデータシート）の 1/3
    M04, M03, M06, M02 = (MOT[k].peak * 1000 for k in ("RS04", "RS03", "RS06", "RS02"))
    cases = [("太もも上（ヨーモーターの下の筒）", "thigh_upper", (-150.0, -190.0, -225.0, -262.0), M04, M04), ("太もも下（首）", "thigh_lower", (-289.0, -297.0, -304.0), M04, M04),
             ("すね上（足首モーターの下の筒）", "shank_upper", (-225.0, -250.0, -280.0), M04, M04 * 0.5), ("すね下（フォークの上）", "shank_lower", (-305.0, -312.0), M03, M04 * 0.4),
             ("腰のハウジング", "waist_can", (85.0, 105.0, 120.0), M04, M04), ("上腕上", "uarm_upper", (-100.0, -130.0, -160.0), M06, M06), ("上腕下（首）", "uarm_lower", (-183.0, -190.0, -198.0), M06, M06),
             ("前腕", "forearm", (-80.0, -120.0, -170.0), M02, M02)]
    rows, worst, ww = [["部品", "断面の高さ z mm", "前後の曲げ MPa", "左右の曲げ MPa"]], 0.0, ""
    for label, n, zs, Mfb, Mlr in cases:
        m = to_mesh(ctx.shapes[n])
        for z in zs:
            A_, Zx, Zy = _bending(section_z(m, z + 0.013))
            a, b = Mfb / Zy, Mlr / Zx
            if max(a, b) > worst:
                worst, ww = max(a, b), label
            rows.append([label, f"{z:.0f}", f"{a:.1f}", f"{b:.1f}"])
    return {"ok": worst < limit, "table": rows,
            "summary": f"モーターのピークトルクがそのままかかったときの最大は約 {worst:.1f} MPa（{ww}。目安の上限 {limit:.0f} MPa = PAHT-CF の層間の曲げ強さ 49 MPa〔吸湿時〕の 1/3）。はりの計算で、応力集中と衝撃は別に見る"}


def motor_power(mot, tau, w=0.0):
    """モーター 1 個の電力 [W]: 銅損（線間抵抗と N·m/Arms から）＋機械出力＋待機"""
    m = MOT[mot]
    i = abs(tau) / m.Kt
    return 1.5 * m.Rl * i * i + max(0.0, tau * w) + 1.9


@project.check("電源と稼働時間の目安")
def check_power(ctx):
    Wh = 44.4 * 8.0
    base = 25.0 + 4.0 + 4 * 2.0                                      # Jetson・カメラ・小型サーボ
    rows = [["状態", "モーター W", "制御・センサ W", "合計 W", "時間（電池の 80%）"]]
    res = {}
    for label, pose, sup in (("立つ", "stand", "LR"), ("しゃがんで止まる（股 540mm）", "squat", "LR")):
        tq, _, _ = torques(ctx, POSES[pose], sup)
        P = sum(motor_power(JOINT_MOTOR[j[2:]], t) for j, t in tq.items()) + 1.9
        res[label] = P + base
        rows.append([label, f"{P:.0f}", f"{base:.0f}", f"{P + base:.0f}", f"{Wh * 0.8 / (P + base) * 60:.0f} 分"])
    for label, w in (("歩く 0.3 m/s", 236.0), ("歩く 0.5 m/s", 366.0)):   # 歩行: tools/sim_check.py の平均（銅損＋機械出力。回生は数えない）
        Pw = w + 23 * 1.9
        res[label] = Pw + base
        rows.append([label + "（シミュレーションの平均から）", f"{Pw:.0f}", f"{base:.0f}", f"{Pw + base:.0f}", f"{Wh * 0.8 / (Pw + base) * 60:.0f} 分"])
    return {"ok": True, "table": rows, "summary": f"電池 6S 8000mAh ×2 直列 = {Wh:.0f} Wh。立って約 {Wh * 0.8 / res['立つ'] * 60:.0f} 分、0.3 m/s で歩いて約 {Wh * 0.8 / res['歩く 0.3 m/s'] * 60:.0f} 分の見込み",
            "details": ["満充電で 50.4 V、放電終止（3.5 V/セル）で 42 V。モーター（15〜60 V）・電源基板（20〜62 V）の範囲内",
                        "電源基板は 1 系統 20 A（瞬間 40 A）× 4。左脚・右脚・左腕・右腕＋腰で分ける。片脚の瞬間最大は 約 40 A × 48 V ≈ 1.9 kW",
                        "転んだときや急停止の回生は電源基板の放電回路（58 V で動作）と外付け抵抗で吸収する"]}


@project.check("印刷量の目安")
def check_print(ctx):
    rows = [["部品", "個数", "1 個 g", "合計 g", "材料"]]
    tot = {}
    for n, d in ctx.project.parts.items():
        if d.kind != "printed" or n not in ctx.part_mass or d.qty == 0:
            continue
        g = ctx.part_mass[n]
        rows.append([n, d.qty, f"{g:.0f}", f"{g * d.qty:.0f}", d.material])
        tot[d.material] = tot.get(d.material, 0) + g * d.qty
    hrs = tot.get("PAHT-CF", 0) / 16 + tot.get("ASA", 0) / 20
    n = sum(r[1] for r in rows[1:])
    return {"ok": True, "table": rows, "summary": f"{len(rows) - 1} 種・{n} 個。PAHT-CF 約 {tot.get('PAHT-CF', 0) / 1000:.1f} kg、ASA 約 {tot.get('ASA', 0) / 1000:.1f} kg。印刷時間の目安 約 {hrs:.0f} 時間（0.2 mm 層の概算）"}


# ------------------------------------------------------------ 組立の経路
def _steps(p):
    """(説明, 動かす部品, 相手, 差し込む前 → 完了 の変換の列)。腕と脚はまっすぐ（全関節 0）で調べる。左側で代表させる（右は鏡像）"""
    def slide(dx, dy, dz, n=14):
        return [T(dx * k / n, dy * k / n, dz * k / n) for k in range(n, -1, -1)]

    def hook(pre, off, n=12):
        """pre 方向にずらした位置から、off だけ横にずらしたまま進み、最後に横へ戻す"""
        a = [T(*(np.array(pre) * k / n + np.array(off))) for k in range(n, -1, -1)]
        return a + [T(*(np.array(off) * k / 4)) for k in (3, 2, 1, 0)]
    h = np.array([0, p.hip_y, 0.0])
    S = [
        ("股ピッチのモーター → 骨盤（内側から）", ["L_hip_pitch_m"], ["pelvis_L"], slide(0, -60, 0)),
        ("左右の骨盤を合わせる", ["pelvis_L", "L_hip_pitch_m"], ["pelvis_R", "R_hip_pitch_m"], slide(0, 60, 0)),
        ("腰のハウジング → 骨盤（上から）", ["waist_can", "waist_m"], ["pelvis_L", "pelvis_R"], slide(0, 0, 60)),
        ("腰のモーター → ハウジング（下から）", ["waist_m"], ["waist_can"], slide(0, 0, -70)),
        ("股ブラケット → 股ピッチのモーター（外から）", ["L_hip_bracket"], ["pelvis_L", "L_hip_pitch_m", "L_hip_pitch_out"], slide(0, 60, 0)),
        ("股ロールのモーター → 股ブラケット（前から）", ["L_hip_roll_m"], ["L_hip_bracket"], slide(70, 0, 0)),
        ("股ヨーのモーター → 太もも上（下から）", ["L_hip_yaw_m"], ["L_thigh_upper"], slide(0, 0, -200, 20)),
        ("股ロールの U ＋ 太もも上 → 股ロールのモーター（下から。3.3 mm 前へずらして入れ、戻す）", ["L_hip_yoke", "L_thigh_upper", "L_hip_yaw_m", "L_hip_collar"],
         ["L_hip_roll_m", "L_hip_roll_out", "L_hip_bracket", "pelvis_L"], hook((0, 0, -90), (3.3, 0, 0))),
        ("股ロールの軸受ピン（後ろから）", ["L_hip_pivot"], ["L_hip_yoke", "L_hip_bracket", "L_hip_roll_brg"], slide(-40, 0, 0)),
        ("ひざのモーター → 太もも下（外から）", ["L_knee_m"], ["L_thigh_lower"], slide(0, 70, 0)),
        ("太もも下 → 太もも上（下から）", ["L_thigh_lower", "L_knee_m"], ["L_thigh_upper", "L_hip_yaw_m"], slide(0, 0, -60)),
        ("ひざの U ＋ すね → ひざのモーター（下から。3.3 mm 外へずらして入れ、戻す）", ["L_knee_yoke", "L_shank_upper"], ["L_knee_m", "L_knee_out", "L_thigh_lower"], hook((0, 0, -110), (0, 3.3, 0))),
        ("足首ピッチのモーター → すね（外から）", ["L_ankle_pitch_m"], ["L_shank_upper"], slide(0, 70, 0)),
        ("すね下 → すね上（下から）", ["L_shank_lower"], ["L_shank_upper"], slide(0, 0, -45)),
        ("足首ブロック → すね下のフォーク（下から）", ["L_ankle_block"], ["L_shank_lower"], slide(0, 0, -50)),
        ("足首ロールのモーター → 足首ブロック（前から）", ["L_ankle_roll_m"], ["L_ankle_block"], slide(60, 0, 0)),
        ("足 → 足首ロールのモーター（下から。0.5 mm 前へずらす）", ["L_foot"], ["L_ankle_roll_m", "L_ankle_roll_out", "L_ankle_block"], hook((0, 0, -70), (0.5, 0, 0))),
        ("電池室 → フレームの間（上から。首の台を付ける前に）", ["core_box", "power_board", "servo_drv"], ["frame0", "frame1", "frame2", "frame3", "torso_base"], slide(0, 0, 380, 24)),
        ("電池 → 電池室（後ろから）", ["battery0", "battery1"], ["core_box", "frame2", "frame3", "deck", "torso_base"], slide(-90, 0, 0)),
        ("肩ピッチのモーター ＋ 台 → フレーム（横から）", ["sm_L", "L_sh_pitch_m"], ["frame0", "frame2", "torso_top", "panel", "can_hub", "dcdc"], slide(0, 70, 0)),
        ("肩ロールのモーター → 肩ブラケット（前から）", ["L_sh_roll_m"], ["L_sh_bracket"], slide(60, 0, 0)),
        ("肩の U → 肩ロールのモーター（下から。0.5 mm 前へずらす）", ["L_sh_yoke"], ["L_sh_roll_m", "L_sh_roll_out", "L_sh_bracket"], hook((0, 0, -70), (0.5, 0, 0))),
        ("肩ヨーのモーター → 上腕上（下から）", ["L_sh_yaw_m"], ["L_uarm_upper"], slide(0, 0, -110, 18)),
        ("ひじのモーター → 上腕下（外から）", ["L_elbow_m"], ["L_uarm_lower"], slide(0, 60, 0)),
        ("上腕下 → 上腕上（下から）", ["L_uarm_lower", "L_elbow_m"], ["L_uarm_upper", "L_sh_yaw_m"], slide(0, 0, -45)),
        ("ひじの U ＋ 前腕 → ひじのモーター（下から。0.5 mm 外へずらす）", ["L_el_yoke", "L_forearm"], ["L_elbow_m", "L_elbow_out", "L_uarm_lower"], hook((0, 0, -80), (0, 0.5, 0))),
        ("手首のモーター → 前腕（上から）", ["L_wrist_m"], ["L_forearm"], slide(0, 0, 130, 20)),
        ("グリッパのサーボ → 手のひら（先端から）", ["L_grip_servo"], ["L_palm"], slide(0, 0, -50)),
        ("首の柱 → 首の台の軸受（上から）", ["neck_post"], ["torso_top", "neck_brg"], slide(0, 0, 40)),
        ("首ピッチのサーボ → 首の柱（前から）", ["neck_pitch_servo"], ["neck_post"], slide(50, 0, 0)),
        ("頭の外装・前（前から）", ["head_front", "visor"], ["head_frame", "camera", "neck_post"], slide(60, 0, 0)),
        ("頭の外装・後ろ（後ろから）", ["head_back"], ["head_front", "head_frame", "camera", "neck_post"], slide(-80, 0, 0)),
        ("胸の外装（前から）", ["cover_front_lower", "cover_front_upper"], ["frame0", "frame1", "sm_L", "sm_R", "torso_top", "panel", "can_hub", "deck", "jetson", "power_board"], slide(60, 0, 0)),
        ("背中の外装（後ろから）", ["cover_back_lower", "cover_back_upper"], ["frame2", "frame3", "sm_L", "sm_R", "torso_top", "battery0", "battery1", "core_box", "cover_front_lower", "cover_front_upper"], slide(-60, 0, 0)),
    ]
    return S


@project.check("組立の経路（差し込みの途中の干渉）")
def check_assembly(ctx):
    from kenzu.assembly import CollisionWorld
    from kenzu.geom import to_mesh
    p = ctx.p
    by = {i.name: i for i in ctx.layout({})}
    need = {by[n].part for _, a, b, _ in _steps(p) for n in a + b}
    world = CollisionWorld({n: to_mesh(ctx.shapes[n], tol=0.02, ang=0.12) for n in need})
    rows, ok = [["手順", "状態の数", "最大の重なり mm³", "判定"]], True
    for label, mov, fix, states in _steps(p):
        worst, where = 0.0, ""
        F = [(f, world.placed(by[f])) for f in fix]
        for S in states:
            for m in mov:
                A_ = world.placed(Inst(m, by[m].part, S @ by[m].M))
                for f, q in F:
                    v = (A_ ^ q).volume()
                    if v > worst:
                        worst, where = v, f"{m}×{f}"
        good = worst < 1.5
        ok &= good
        rows.append([label, len(states), f"{worst:.2f}" + ("" if good else f"（{where}）"), "OK" if good else "引っかかる"])
    return {"ok": ok, "table": rows, "summary": f"{len(rows) - 1} 手順すべて、引っかからずに差し込める" if ok else
            "引っかかる手順: " + " / ".join(f"{r[0]} {r[2]}" for r in rows[1:] if r[3] != "OK")}
