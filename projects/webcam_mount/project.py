"""Webカメラ底面のバヨネット（差し込んでひねる）マウント

座標系（全部品共通）: カメラの底面 = z=0 の平面。カメラ本体は z<0 側、取り付ける部品は z>0 側。
Z 軸 = マウントの中心軸。スリットは X 軸上（0° と 180°）。
"""
import math

from build123d import Circle, Cylinder, Pos, Polygon, Rectangle, Rot, Plane, Align, extrude, revolve, Axis

from kenzu import Project, twist_insert_states

project = Project("webcam_mount", title="Webカメラ ツイストロック マウント",
                  desc="カメラ底面の受け口に差し込み、45°ひねって固定する部品と、受け口を再現した確認用ゲージ")
p = project.p

# ---- カメラ側の実測値 ----
G = "カメラ側（実測）"
project.param("inner_d", 33.0, "中央のボス（内側の円）の直径", group=G)
project.param("groove_w", 6.0, "ボスと外側の円の間の溝の幅（外側の円 = Φ45）", group=G)
project.param("slot_reach", 11.0, "スリット部：内側の円から外側までの幅", group=G)
project.param("slot_w", 12.0, "スリットの幅（周方向）※写真からの推定", group=G)
project.param("lip_t", 3.0, "スリットの縁（張り出し部）の厚み", group=G)
project.param("twist_deg", 45.0, "ひねる角度（＋はプラグ側から見て反時計回り）", unit="°", group=G)
project.param("boss_top", 0.0, "ボス上面の高さ（カメラ底面基準、＋で飛び出し）", group=G)

# ---- プラグ（取り付ける部品）----
P = "プラグ"
project.param("clearance", 0.25, "片側のすき間", group=P)
project.param("tab_w", 10.0, "ツメの幅", group=P)
project.param("tab_t", 1.5, "ツメの厚み", group=P)
project.param("neck_gap", 0.2, "縁の厚みに対する首の遊び", group=P)
project.param("shoulder_w", 1.0, "肩がカメラ底面に当たる幅（穴の縁から外側へ）", group=P)
project.param("grip_r", 30.0, "円すいつばの最大半径", group=P)
project.param("rim_h", 1.0, "つば外周の垂直部分の高さ", group=P)

# ---- ゲージ（受け口の再現）----
Q = "ゲージ"
project.param("gauge_r", 31.0, "ゲージの外半径", group=Q)
project.param("channel_extra", 0.3, "ツメが回る空間の、ツメに対する余裕（高さ方向）", group=Q)
project.param("stop_margin", 2.0, "回し切った位置から回り止めまでの余裕", unit="°", group=Q)
project.param("floor_t", 2.0, "ゲージの底の厚み", group=Q)

project.note("スリットの周方向の幅（slot_w=12mm）は写真からの推定値です。")
project.note("カメラ側の、縁の下の空間の高さは未計測です。ゲージは ツメ厚＋遊び＋余裕 の高さで作っています。")
project.note("ひねる向きは、プラグ側（カメラの底面を見る向き）から見て反時計回りと仮定しています。逆なら twist_deg を負にします。")
project.note("中央のボスは、カメラ底面と同じ高さ（boss_top=0）と仮定しています。")


# ---- 共通で使う寸法（両部品から参照）----
def dims(p):
    r_boss = p.inner_d / 2                  # 16.5
    r_hole = r_boss + p.groove_w            # 22.5 縁の内側（穴）の半径
    r_slot = r_boss + p.slot_reach          # 27.5 スリットの奥
    c = p.clearance
    z_tab_top = -(p.lip_t + p.neck_gap)
    return dict(r_boss=r_boss, r_hole=r_hole, r_slot=r_slot,
                r_in=r_boss + c, r_out=r_hole - c, r_tab=r_slot - c,
                z_tab_top=z_tab_top, z_tab_bot=z_tab_top - p.tab_t)


def tab_sketch(width, r_from, r_to):
    """X 軸上の、先端が円弧のツメ（0° と 180° の 2 本）。"""
    one = Pos((r_from + r_to + 2) / 2, 0) * Rectangle(r_to + 2 - r_from, width) & Circle(r_to)
    return one + Rot(0, 0, 180) * one


def sector(r, a0, a1, step=2.0):
    """半径 r、角度 a0〜a1（度）の扇形。"""
    n = max(2, int(abs(a1 - a0) / step) + 1)
    R = r + 5
    pts = [(0, 0)] + [(R * math.cos(math.radians(a0 + (a1 - a0) * i / (n - 1))),
                       R * math.sin(math.radians(a0 + (a1 - a0) * i / (n - 1)))) for i in range(n)]
    return Polygon(*pts, align=None) & Circle(r)


@project.part(color="#e08a3c", desc="ツイストロックのプラグ（ツメを下にして印刷）")
def plug(p):
    d = dims(p)
    z_face = 0.0
    r_sh = d["r_hole"] + p.shoulder_w
    z_cone_top = z_face + (p.grip_r - r_sh)          # 45°
    z_top = z_cone_top + p.rim_h
    z_in = max(z_face, p.boss_top + 0.5)              # 内側を広げ始める高さ（ボスをよける）
    prof = [(d["r_in"], d["z_tab_bot"]), (d["r_out"], d["z_tab_bot"]), (d["r_out"], z_face), (r_sh, z_face),
            (p.grip_r, z_cone_top), (p.grip_r, z_top), (d["r_in"] + (z_top - z_in), z_top), (d["r_in"], z_in)]
    body = revolve(Plane.XZ * Polygon(*prof, align=None), Axis.Z)
    tabs = tab_sketch(p.tab_w, d["r_out"] - 3, d["r_tab"]) - Circle(d["r_in"])
    return body + Pos(0, 0, d["z_tab_bot"]) * extrude(tabs, p.tab_t)


@project.part(color="#7a8ea8", desc="カメラ側の受け口を再現した確認用ゲージ（受け口を下にして印刷）",
              print_rotation=(180, 0, 0))
def socket_gauge(p):
    d = dims(p)
    ch_h = p.neck_gap + p.tab_t + p.channel_extra
    z_ch_top = -p.lip_t
    z_ch_bot = z_ch_top - ch_h
    z_floor = z_ch_bot - p.floor_t
    depth = -z_ch_bot
    a_slot = math.degrees(math.asin(p.slot_w / 2 / d["r_slot"]))
    # 平行な側面のツメは、内側（縁の穴の半径）で角度方向に最も広がる
    a_tab = math.degrees(math.asin(p.tab_w / 2 / d["r_hole"]))
    a0, a1 = (-a_slot, p.twist_deg + a_tab + p.stop_margin) if p.twist_deg >= 0 else \
             (p.twist_deg - a_tab - p.stop_margin, a_slot)

    body = Pos(0, 0, z_floor) * Cylinder(p.gauge_r, -z_floor, align=(Align.CENTER, Align.CENTER, Align.MIN))
    groove = Circle(d["r_hole"]) - Circle(d["r_boss"])
    slots = tab_sketch(p.slot_w, d["r_boss"] - 1, d["r_slot"]) - Circle(d["r_boss"])
    channel = (sector(d["r_slot"], a0, a1) + Rot(0, 0, 180) * sector(d["r_slot"], a0, a1)) - Circle(d["r_boss"])
    body -= Pos(0, 0, z_ch_bot) * extrude(groove + slots, depth)
    body -= Pos(0, 0, z_ch_bot) * extrude(channel, ch_h)
    if p.boss_top > 0:
        body += Pos(0, 0, 0) * extrude(Circle(d["r_boss"]), p.boss_top)
    return body


# ---- 動き：ゲージに差し込んでから、ひねる ----
project.motion("twist_lock", moving="plug", fixed="socket_gauge",
               states=twist_insert_states(insert_from=6.0, twist_deg=p.twist_deg),
               desc="スリットに合わせて真上から差し込み、そのまま twist_deg ひねる。各状態で干渉がないことを確認する。")

project.assembly("locked", {"socket_gauge": Pos(0, 0, 0), "plug": Rot(0, 0, p.twist_deg)},
                 desc="ひねり終えた（ロックした）状態", section_angle=p.twist_deg)
