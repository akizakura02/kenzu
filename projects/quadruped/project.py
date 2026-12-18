"""4 脚ロボット（Stanford Pupper 風）— Raspberry Pi 4 + STS3215(12V) ×12

座標系（全体 G）: x 前、y 左、z 上。原点は胴体の中心、z=0 は股関節（外転）軸の高さ。
各脚は「正準脚座標 L」（左前脚の向き、外転軸上の点が原点）で部品を作り、
脚ごとの位置と鏡像（右脚・後脚）を変換行列で与える。

関節（各脚 3 自由度）:
  abd（外転 γ）  … x 軸まわり。＋で足先が外側へ
  hip（股 α）    … y 軸まわり。＋でひざが後ろへ（全脚ひざは後ろ向き）
  knee（ひざ β） … ＋で曲げる（0 で脚がまっすぐ）

サーボのローカル座標 J（STS3215 の実測 STEP から寸法を採用）:
  原点 = 出力軸上・ケース厚みの中央、+Z = 駆動側ホーン、+X = 軸に近い側の端（自由側）
  ケース X∈[-35.11, 10.11], Y∈±12.36, Z∈±16.6。ホーン外面 Z=±18.63。補助側の根元寄りに 1.9mm の出っ張り（Waveshare 公式 STEP）
"""
import math
from pathlib import Path

import numpy as np
from build123d import (Align, Axis, Box, Circle, Cone, Cylinder, Polygon, Pos, Rectangle, Rot, Sphere,
                       chamfer, extrude, fillet, Plane, loft)

from kenzu import Project
from kenzu.assembly import FLIP_X, FLIP_Y, Inst, Rx, Ry, Rz, T, apply, frame, to_location

project = Project("quadruped", title="4脚ロボット（ラズパイ4 + STS3215×12）",
                  desc="Stanford Pupper 風の学習用 4 脚ロボット。全関節をホーン両面で支える U 字ブラケット構造")
p = project.p
project.bed = (256, 256, 256)
MIN = (Align.CENTER, Align.CENTER, Align.MIN)

# ======================================================================
# パラメータ
# ======================================================================
G = "サーボ STS3215（Waveshare 公式 STEP から）"
project.param("sv_free", 10.11, "出力軸から自由側の端まで", group=G)
project.param("sv_dead", 35.11, "出力軸から反対側の端まで", group=G)
project.param("sv_hy", 12.36, "ケース幅の半分", group=G)
project.param("sv_hz", 16.6, "ケース厚みの半分（ホーン方向。実物 +16.52 / −16.58）", group=G)
project.param("horn_top", 18.63, "駆動ホーン外面の高さ", group=G)
project.param("horn_bot", 18.63, "補助ホーン外面の高さ（逆向き）", group=G)
project.param("horn_r", 10.0, "ホーン半径（Φ20）", group=G)
project.param("horn_pcd", 4.95, "ホーンねじ穴の位置（±4.95 の正方形 = PCDΦ14）", group=G)
project.param("bump_d0", 19.3, "補助側の出っ張り: 軸から根元側への開始", group=G)
project.param("bump_d1", 29.75, "補助側の出っ張り: 終わり", group=G)
project.param("bump_hy", 9.25, "補助側の出っ張り: 幅の半分", group=G)
project.param("bump_z", 18.48, "補助側の出っ張り: 中心からの高さ（ケース面から 1.9）", group=G)
project.param("scr_drv", 29.0, "ケース固定ねじ穴（M2）: 駆動側の面、軸から根元側へ", group=G)
project.param("scr_idl", 32.75, "ケース固定ねじ穴（M2）: 補助側の面、軸から根元側へ", group=G)
project.param("scr_y", 10.25, "ケース固定ねじ穴の幅方向の位置 ±", group=G)
project.param("dead_r", 26.0, "子リンクが届かない「保持してよい」領域の開始半径", group=G)
project.param("servo_mass", 55.0, "サーボ 1 個の質量", unit="g", group=G)

K = "骨格"
project.param("hip_x", 102.0, "外転軸（股）の前後位置 ±", group=K)
project.param("abd_y", 36.2, "外転軸の左右位置 ±", group=K)
project.param("leg_y", 46.5, "外転軸から股サーボ（脚の面）までの横オフセット", group=K)
project.param("L1", 100.0, "太もも長さ（股軸→ひざ軸）", group=K)
project.param("L2", 105.0, "すね長さ（ひざ軸→足先の接地点。市販ゴムの底まで）", group=K)
project.param("foot_r", 11.0, "足先の半径（市販ゴムキャップの外径の半分。衝突モデルの球の半径）", group=K)

B = "ブラケット"
project.param("arm_t", 4.0, "ホーンに付く腕の厚み（M3×6 ねじで約 2mm かかる）", group=B)
project.param("arm_r", 10.8, "腕の中心円の半径（ホーン Φ20 + 余裕）", group=B)
project.param("paddle", 7.0, "腕からウェブまでの帯の半幅", group=B)
project.param("web_r", 16.0, "U 字ウェブの内側半径（サーボ端の角 R14.5 をよける）", group=B)
project.param("web_t", 7.0, "すねの U 字ウェブの厚み", group=B)
project.param("sh_web_t", 4.0, "肩の U 字ウェブの厚み（太もも内側の腕との間をあけるため薄め）", group=B)
project.param("sh_top", 40.5, "肩の上面の高さ（外転軸から）", group=B)
project.param("sh_sock", 20.0, "股サーボの受け（袋）の下端の高さ。サーボは深さ約 15mm 入る", group=B)
project.param("hs_d", 6.0, "ホーンねじ（M3 ボタンボルト ISO 7380）の頭の径＋余裕", group=B)
project.param("hs_h", 1.8, "ホーンねじの頭の高さ", group=B)
project.param("clr", 0.15, "サーボケースと受け部のすき間", group=B)
project.param("u_gap", 0.2, "一体型 U の腕とホーンのすき間（ねじで引き寄せる）", group=B)
project.param("slot_d", 1.75, "U の腕の内面の溝の深さ（ホーン中央のねじ頭 1.5mm が通る）", group=B)
project.param("bridge_gap", 0.35, "ブリッジで刷る天井の下のすき間（垂れの分を見込む）", group=B)

FT = "足先（市販の椅子脚ゴムキャップ・内径 16mm）"
project.param("cap_id", 16.0, "キャップの内径（呼び）", group=FT)
project.param("cap_od", 22.0, "キャップの外径", group=FT)
project.param("cap_h", 28.5, "キャップの高さ", group=FT)
project.param("cap_bottom", 6.0, "キャップの底の厚み（実物を測って直すと、すねの長さが自動で合う）", group=FT)
project.param("tip_d", 16.2, "すね先の丸棒の直径（キャップに差し込む。ゆるければ大きく）", group=FT)

C = "胴体"
project.param("body_x", 76.0, "胴体箱の長さの半分", group=C)
project.param("body_y", 55.0, "胴体箱の幅の半分", group=C)
project.param("floor_z", -27.0, "床の下面", group=C)
project.param("top_z", 36.0, "壁の上端（天板の下面）", group=C)
project.param("wall", 2.5, "壁の厚み", group=C)
project.param("side_chamfer", 12.0, "胴体の下側の角の 45° 面取り（内転したときの太ももの逃げ）", group=C)
project.param("nose_t", 6.4, "鼻先の壁の厚み（外転サーボの駆動面より前。全長 250mm でベッドに収める）", group=C)
project.param("nose_y", 18.0, "鼻（外転サーボを差し込むトンネル）の幅の半分", group=C)
project.param("roof_t", 4.5, "トンネルの天井の厚み", group=C)
project.param("pi_x0", -33.5, "ラズパイ基板の後ろの端（USB/LAN 側）。後ろに USB プラグの空間をとる", group=C)
project.param("nut_af", 5.7, "M3 ナットの溝の幅（ナットの二面幅 5.5 + すき間）", group=C)
project.param("nut_t", 2.8, "M3 ナットの溝の厚み（ナット 2.4 + すき間）", group=C)

project.printer.update(max_overhang_deg=50.0, ok_overhang_mm=2.5, max_bridge_mm=40.0)

project.note("サーボ寸法は Waveshare 公式の ST3215 STEP・図面から計測（ケース厚み 33.1、ホーン外面間 37.25、補助側の根元寄りに 1.9mm の出っ張り）。")
project.note("ケース固定ねじ穴（M2 タッピング用）の深さは、公式の STEP では駆動側 1.4mm・補助側 2.8mm と浅く描かれています（簡略化の可能性あり）。実物の深さを確かめ、奥に当たったら無理に締めないでください。")
project.note("ホーンのねじ穴は、公式の STEP ではケースに対して 0°/90° の位置（ブラケットは 45°）。径は同じ Φ14 なので、力を抜いて手で回して合わせ、組んだあとに servo_setup.py の setmid で 0 点を決めます。")
project.note("熱圧入インサートは使いません。締結は、ホーンの M3×6、サーボケースと基板のタッピングねじ、ふた類の M3 ＋ナット 3 組だけです。")
project.note("ホーン固定は M3×6（腕 4mm + すき間 0.2mm + ホーン約 1.8mm）。M3×8 以上はケースに当たるので使わないこと。")
project.note("肩・太もも・すねはすべて一体型の U 字で、サーボを開いた側から差し込みます。腕の内面の溝をホーン中央のねじ頭が通るので、中央ねじは外しません（頭の高さ 1.5mm・直径 5.2mm を想定）。")
project.note("外転サーボは胴体の横からトンネルへ差し込み、鼻先からサーボ付属の M2×6 を 2 本ずつ締めて抜け止めにします。")
project.note("足先は内径 16mm の市販ゴムキャップを、すね先の丸棒 Φ16.2 に差し込むだけです。底の厚み cap_bottom は商品ごとに違う（4〜8mm）ので、届いたら測って直してください。")
project.note("市販キャップの底は平らなので、すねが傾くと縁で接地します。シミュレーションの衝突形状は半径 foot_r の球で近似しています。")
project.note("ドライバ基板 2 枚（各 6 サーボ）。DC ジャックの電流が心配な場合はねじ端子へ配線してください。")
project.note("電子部品の外形（ラズパイ・電池・降圧・IMU・カメラ・スイッチ）は箱で近似しています。")
project.note("関節の可動範囲（干渉なしを検査済み）: 外転 γ −30〜+30°（股の高さ 70mm 以下は ±12°）、股 α −95〜+95°、ひざ β −15〜+155°。ソフト側でこの範囲に制限してください。")
project.note("立ち姿勢は足先を股の真下より 17mm 後ろに置きます（ひざが後ろ向きで重心が後ろへ寄るため。Pupper の制御なら x_shift = −0.017 m）。")
project.note("電池は底のふた（後ろの爪 2 つ ＋ 前の M3×8 皿ねじ 1 本）から出し入れします。")
project.note("カメラはコネクタを上にして付けるので、画像は上下左右とも反転（180° 回転）して使ってください。")
project.note("配線は脚ごとにドライバ → 外転 → 股 → ひざのデイジーチェーン。関節をまたぐところは可動範囲いっぱいでも引っ張られない長さにしてください。")


# ======================================================================
# 小道具
# ======================================================================
def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)


def mv(shape, M):
    loc, mir = to_location(M)
    assert not mir
    return shape.moved(loc)


def cyl_x(r, x0, x1, y, z):
    return Pos((x0 + x1) / 2, y, z) * Rot(0, 90, 0) * Cylinder(r, x1 - x0)


def cyl_y(r, y0, y1, x, z):
    return Pos(x, (y0 + y1) / 2, z) * Rot(90, 0, 0) * Cylinder(r, y1 - y0)


def cyl_z(r, z0, z1, x, y):
    return Pos(x, y, (z0 + z1) / 2) * Cylinder(r, z1 - z0)



# サーボの J 座標系 → 正準脚座標 L（脚は左前・関節角 0 の状態）
def M_A():   # 外転サーボ: 軸 +x（駆動ホーン前）、自由側 +y（外側）
    return frame((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0))


def M_H(p):  # 股サーボ: 軸 −y（駆動ホーン内側）、自由側 −z（下）
    return frame((0, p.leg_y, 0), (0, 0, -1), (1, 0, 0), (0, -1, 0))


def M_K(p):  # ひざサーボ（太もも座標・α=0）: 自由側 +x（曲げる側）、本体は後ろへ
    return frame((0, p.leg_y, -p.L1), (1, 0, 0), (0, 0, 1), (0, -1, 0))


def slab_y(sk, y0, y1):
    """XZ 平面の図形（スケッチ座標 = (x, z)）を y∈[y0, y1] の板にする。多角形の巻き方向に依存しない。"""
    s = extrude(Plane.XZ * sk, abs(y1 - y0), dir=(0, 1, 0))
    bb = s.bounding_box()
    return Pos(0, min(y0, y1) - bb.min.Y, 0) * s


def slab_x(pts, x0, x1):
    """YZ 平面の多角形（点 = (y, z)）を x∈[x0, x1] の柱にする。"""
    s = extrude(Plane.YZ * Polygon(*pts, align=None), abs(x1 - x0), dir=(1, 0, 0))
    bb = s.bounding_box()
    return Pos(min(x0, x1) - bb.min.X, 0, 0) * s


def teardrop_sketch(r, n=48):
    """涙形（上がとがる円）の 2D 図形。円と三角形の和にすると継ぎ目に細かい面が残るので、1 つの多角形で作る。"""
    pts = [(r * math.cos(t), r * math.sin(t)) for t in np.linspace(math.radians(135), math.radians(405), n)]
    pts.append((0.0, r * math.sqrt(2)))
    return Polygon(*pts, align=None)


def teardrop_y(r, y0, y1, x, z):
    """y 方向の涙形の穴。立てて印刷する壁の横穴をサポートなしで作る。"""
    return Pos(x, 0, z) * slab_y(teardrop_sketch(r), y0, y1)


def horn_arms(p, L, hw=None, tip=(-1, 0)):
    """一体型 U の 2 枚の腕（J 座標: 軸 = z、ウェブは +X 側、サーボは −X 側の口から入る）。
    戻り値 = (足す形, 引く形)。引く形は、ウェブなどを全部足したあとでまとめて引くこと。
    L = 帯の先端（軸から）、hw = 帯の半幅、tip = 中央の穴の涙形のとがる向き（印刷で上になる向き）"""
    hw = p.paddle if hw is None else hw
    zi = p.horn_top + p.u_gap                       # 腕の内面（ホーン外面 + すき間）。駆動側・補助側とも同じ
    zo = zi + p.arm_t
    sk = Circle(p.arm_r) + Pos(L / 2, 0) * Rectangle(L, 2 * hw)
    ang = math.degrees(math.atan2(tip[1], tip[0])) - 90.0
    adds, cuts = [], []
    for s in (-1, 1):
        z0 = zi if s > 0 else -zo
        adds.append(Pos(0, 0, z0) * extrude(sk, p.arm_t))
        for sx in (-1, 1):
            for sy in (-1, 1):
                cuts.append(cyl_z(1.7, z0 - 0.5, z0 + p.arm_t + 0.5, sx * p.horn_pcd, sy * p.horn_pcd))
        cuts.append(Pos(0, 0, z0 - 0.5) * extrude(Rot(0, 0, ang) * teardrop_sketch(3.6), p.arm_t + 1.0))
        # 差し込みの溝（口から中心まで）。浅い溝 = 補助ホーンのボス、深い溝 = 駆動ホーンの中央ねじの頭。
        # 両方の腕に同じ溝を付けるので、どちら向きでも差し込める
        for (hw_s, d) in ((4.0, 0.8), (3.5, p.slot_d)):
            za, zb = sorted((s * (zi - 0.1), s * (zi + d)))
            cuts.append(box(-p.arm_r - 30.0, 0.0, -hw_s, hw_s, za, zb))
    return adds, cuts


def hmid(p):
    """ホーンの中間面の J z（脚の面）。"""
    return (p.horn_top - p.horn_bot) / 2


def servo_bump_cut(p, c, depth):
    """補助側の出っ張りの逃げ（J 座標）。depth = 出っ張りの外へさらに掘る深さ。"""
    return box(-p.bump_d1 - c, -p.bump_d0 + c, -p.bump_hy - c, p.bump_hy + c, -p.bump_z - c - depth, -p.sv_hz + 0.1)


def servo_case_cut(p, c):
    """サーボのケースを受ける空間（すき間 c）。J 座標。"""
    return box(-p.sv_dead - c, p.sv_free + c, -p.sv_hy - c, p.sv_hy + c, -p.sv_hz - c, p.sv_hz + c)


# ======================================================================
# 購入品（外形モデル）
# ======================================================================
@project.part(kind="purchased", mass_g=55.0, color="#3a3a3a", desc="STS3215 12V（J 座標）", qty=12)
def servo(p):
    body = box(-p.sv_dead, p.sv_free, -p.sv_hy, p.sv_hy, -p.sv_hz, p.sv_hz)
    body = chamfer(body.edges().filter_by(Axis.Z).filter_by_position(Axis.X, p.sv_free - 0.1, p.sv_free + 0.1), 2.7)
    hz = p.sv_hz
    top = Pos(0, 0, hz - 0.01) * Cylinder(9.6, p.horn_top - hz + 0.01, align=MIN) + Pos(0, 0, p.horn_top) * Cylinder(2.6, 1.5, align=MIN)
    bot = (Pos(0, 0, -p.horn_bot) * Cylinder(9.6, p.horn_bot - hz + 0.01, align=MIN)
           + Pos(0, 0, -p.horn_bot - 0.55) * Cylinder(3.0, 0.56, align=MIN))
    bump = box(-p.bump_d1, -p.bump_d0, -p.bump_hy, p.bump_hy, -p.bump_z, -hz + 0.01)
    return body + top + bot + bump


@project.part(kind="zone", color="#ff3030", desc="サーボ底面のコネクタと配線の逃げ（立入禁止）", qty=12)
def servo_plug(p):
    return box(-17.0, -11.2, -9.6, 9.6, -27.0, -p.sv_hz)


@project.part(kind="zone", color="#ff8000", desc="ホーンねじの頭（U の腕の外側、J 座標）", qty=12)
def horn_screws(p):
    zo = p.horn_top + p.u_gap + p.arm_t + 0.05
    s = None
    for sx in (-1, 1):
        for sy in (-1, 1):
            for (z0, z1) in ((zo, zo + p.hs_h), (-zo - p.hs_h, -zo)):
                c = cyl_z(p.hs_d / 2, z0, z1, sx * p.horn_pcd, sy * p.horn_pcd)
                s = c if s is None else s + c
    return s


@project.part(kind="purchased", mass_g=185.0, color="#2f6fb0", desc="3S LiPo 2200mAh（105×34.5×26）")
def battery(p):
    return box(-52.5, 52.5, -17.25, 17.25, p.floor_z, p.floor_z + 26.0)


@project.part(kind="purchased", mass_g=66.0, color="#2e8b57", desc="Raspberry Pi 4 + ヒートシンク/ファン（箱で近似）")
def pi4(p):
    x0 = p.pi_x0
    board = box(x0, x0 + 85, -28, 28, 4.0, 5.6)
    parts = box(x0 - 2.5, x0 + 21, -26, 26, 5.6, 21.6) + box(x0 + 25, x0 + 75, -22, 22, 5.6, 25.0)   # USB/LAN（後ろ、基板端から 2.5 出る）とヒートシンク
    return board + parts


@project.part(kind="zone", color="#ff9900", desc="ラズパイの USB に差したプラグとケーブルの曲がり（2 列 × 2 段、長さ 34mm）")
def usb_plugs(p):
    # 基板を 180° 回して置く（USB が後ろ、GPIO が右、USB-C が左）。USB の中心は左の端から 9 と 27 mm（Pi 4 の図面）
    x1 = p.pi_x0 - 2.5
    return box(x1 - 34.0, x1 - 0.1, 28 - 9 - 7.5, 28 - 9 + 7.5, 5.6, 21.6) + box(x1 - 34.0, x1 - 0.1, 28 - 27 - 7.5, 28 - 27 + 7.5, 5.6, 21.6)


@project.part(kind="zone", color="#ff9900", desc="ラズパイの USB-C（給電）に差したプラグ（左側、長さ 24mm）")
def usbc_plug(p):
    x = p.pi_x0 + 85.0 - 11.2
    return box(x - 6.0, x + 6.0, 28.3, 52.0, 3.5, 11.0)


@project.part(kind="purchased", mass_g=16.0, color="#7a3fb0", desc="Waveshare バスサーボドライバ（42×33、側壁に縦置き。部品面は内側）", qty=2)
def driver_board(p):
    return box(-21, 21, -12, 0, -16.5, 16.5)


@project.part(kind="purchased", mass_g=30.0, color="#555555", desc="5V 5A 降圧コンバータ（50×28×15 以下を想定、側壁に両面テープ）")
def buck(p):
    return box(-25, 25, -15, 0, -14, 14)


@project.part(kind="purchased", mass_g=3.0, color="#c0392b", desc="IMU BNO085 ボード")
def imu(p):
    return box(-10, 10, -12.5, 12.5, 0, 4)


CAM_CONN_Z = 14.5        # カメラの背面コネクタが始まる高さ（下の穴の列から）


@project.part(kind="zone", color="#66ccff", desc="カメラの視野（覆いが映り込まないことの確認用。広角版の 102° × 67° で、覆いの縁の少し先まで）")
def camera_view(p):
    x0, x1 = 9.0, CAM_X + 1.0                             # レンズの瞳の位置（先端の 3mm 奥と仮定）〜 覆いの縁の 1mm 先
    ty, tz = math.tan(math.radians(51)), math.tan(math.radians(33.5))
    a = Plane.YZ.offset(x0 + 3.1) * Pos(0, 12.5) * Rectangle(2 * 3.1 * ty, 2 * 3.1 * tz)
    b = Plane.YZ.offset(x1) * Pos(0, 12.5) * Rectangle(2 * (x1 - x0) * ty, 2 * (x1 - x0) * tz)
    return loft([a, b])


@project.part(kind="purchased", mass_g=4.0, color="#111111", desc="Raspberry Pi Camera Module 3（レンズ前向き・コネクタ上。原点 = 下の取付穴の列、基板の裏面）")
def camera(p):
    # 25 × 23.9 mm、取付穴は端から 2 mm・間隔 21 × 12.5 mm、レンズは上の穴の列の高さ（公式の図面）
    return box(0, 2, -12.5, 12.5, -2.0, 21.9) + cyl_x(4.3, 2, 12, 0, 12.4) + box(-3.0, 0.01, -10.5, 10.5, CAM_CONN_Z, 21.5)


@project.part(kind="purchased", mass_g=35.0, color="#999999", desc="電源トグルスイッチ（XT60 付き、ねじ径 12mm。本体 29×17、壁の内側に約 30）")
def power_sw(p):
    body = box(-14.5, 14.5, 0, 30, -8.5, 8.5)                 # 壁の内側の本体＋配線
    bush = cyl_y(6.0, -3.0, 0.0, 0, 0)                         # 壁を通るねじ部（外にナット）
    return body + bush

@project.part(kind="mass", mass_g=107.0, color="#cccccc",
              desc="胴体のねじ 約 7g ＋ 配線（電源線・XT60・分岐・ヒューズ・USB・外転サーボのケーブル）約 100g の見積もり")
def misc_mass(p):
    return Sphere(3)


# 脚のねじ・ケーブル（M3×6 ≈ 0.53g、M2 ≈ 0.25g の見積もり）。
# 干渉検査には入れず、質量と重心・慣性（URDF）にだけ効く点として各リンクに置く
@project.part(kind="mass", mass_g=5.2, color="#888888", qty=4, desc="肩のねじ類（外転ホーン M3×6 ×8、股サーボのケース M2 ×4）")
def hw_hip(p):
    return Sphere(3)


@project.part(kind="mass", mass_g=9.2, color="#888888", qty=4, desc="太もものねじ類（股ホーン M3×6 ×8、ひざサーボのケース M2 ×4）＋ケーブル")
def hw_thigh(p):
    return Sphere(3)


@project.part(kind="mass", mass_g=4.2, color="#888888", qty=4, desc="すねのねじ類（ひざホーン M3×6 ×8）")
def hw_calf(p):
    return Sphere(3)


# ======================================================================
# 肩（一体型 U：外転サーボに外側からかぶせ、上の袋で股サーボの端を受ける）
#   x 方向に前後対称なので、4 脚とも同じ部品
# ======================================================================
def slab_z(pts, z0, z1):
    """XY 平面の多角形を z∈[z0, z1] の柱にする。"""
    return Pos(0, 0, z0) * extrude(Polygon(*pts, align=None), z1 - z0)


@project.part(color="#e08a3c", desc="肩（一体型 U。4 脚共通、上下さかさまに印刷）", print_rotation=(180, 0, 0), qty=4, fill=0.6)
def shoulder(p):
    MA, c = M_A(), p.clr
    xi = p.horn_top + p.u_gap
    xo = xi + p.arm_t                                      # 腕の外面
    Lw = p.web_r + p.sh_web_t
    y_in = p.leg_y - p.sv_hz - 3.0                         # 股サーボの袋の内壁・外壁
    y_out = p.leg_y + p.sv_hz + 3.0
    hx = p.sv_hy + 3.6                                     # 袋の幅の半分
    a, cuts = horn_arms(p, Lw - 0.5, hw=p.arm_r, tip=(0, -1))
    adds = [mv(s, MA) for s in a]
    cuts = [mv(s, MA) for s in cuts]
    adds.append(box(-xo, xo, p.web_r, Lw, -16, 16))                               # ウェブ（サーボ端の外側）
    adds.append(box(-xo, xo, 11, Lw, 14, p.sh_top))                               # 塔
    # 塔から腕へ 45° で下りる板。さかさまに印刷するとき、横へ出る腕の円をサポートなしで支える
    r = p.arm_r - 0.1
    q = r / math.sqrt(2)
    gus = [(-q, q), (11.5, 11.5 + 2 * q), (16.5, 11.5 + 2 * q), (16.5, 0), (0, 0)]
    for s in (-1, 1):
        adds.append(slab_x(gus, s * xi, s * xo))
    plan = [(-xo, Lw - 1), (xo, Lw - 1), (xo, Lw), (hx, Lw + (xo - hx)), (hx, y_out), (-hx, y_out), (-hx, Lw + (xo - hx)), (-xo, Lw)]
    adds.append(slab_z(plan, p.sh_sock, p.sh_top))                                # 橋と袋（股サーボの上端を四方から囲む）
    s = adds[0].fuse(*adds[1:]).clean()
    cuts.append(box(-p.sv_hy - c, p.sv_hy + c, p.leg_y - p.sv_hz - c, p.leg_y + p.sv_hz + c, p.sh_sock - 1, p.sv_dead + c))
    cuts.append(mv(servo_bump_cut(p, c, 4.0), M_H(p)))                            # 補助側の出っ張りの逃げ
    cuts.append(box(-p.bump_hy - c, p.bump_hy + c, p.leg_y + p.sv_hz, y_out + 1, p.sh_sock - 1, p.bump_d0 + 1))
    # 股サーボのケースねじ（M2）: 内側面（駆動）z=scr_drv、外側面（補助）z=scr_idl、x=±scr_y
    for sx in (-1, 1):
        cuts.append(cyl_y(1.1, y_in - 0.5, p.leg_y - p.sv_hz + 0.5, sx * p.scr_y, p.scr_drv))
        cuts.append(cyl_y(2.3, 10.0, y_in + 1.0, sx * p.scr_y, p.scr_drv))        # 内側からドライバーが入る穴
        cuts.append(cyl_y(1.1, p.leg_y + p.sv_hz - 0.5, y_out + 0.5, sx * p.scr_y, p.scr_idl))
    return s.cut(*cuts).clean()


# ======================================================================
# 太もも（一体型 U：股サーボに下からかぶせ、下の袋へひざサーボを前から差し込む）
#   脚の面に対して左右対称なので、4 脚とも同じ部品（ローカル原点 = 股の軸と脚の面の交点、α=0 で下向き）
# ======================================================================
KNEE_FRONT = -24.0      # ひざサーボの袋の前端（ひざの軸から）。これより前はすねが回る


def knee_back(p):
    return -(p.sv_dead + p.clr + 4.2)                      # 袋の後ろの壁の外面（x）


@project.part(color="#3c8dbc", desc="太もも（一体型 U。4 脚共通、股側を上にして立てて印刷・ブリム推奨）", qty=4, fill=0.6)
def thigh(p):
    c, kz = p.clr, -p.L1
    yi = p.horn_top + p.u_gap
    yo = yi + p.arm_t
    zt, zb = kz + p.sv_hy + p.bridge_gap, kz - p.sv_hy - c      # ひざサーボの袋の天井・床
    z1, z0 = zt + 3.6, zb - 3.6
    xr, xf = knee_back(p), KNEE_FRONT
    M = frame((0, 0, 0), (0, 0, -1), (1, 0, 0), (0, -1, 0))     # J → ローカル（M_H と同じ向き）
    adds, cuts = horn_arms(p, 30.0, hw=10.0)
    adds = [mv(s, M) for s in adds]
    cuts = [mv(s, M) for s in cuts]
    # 側板。前の縁は 45° の線（立てて印刷できる）。すねの U（ひざから半径 24 まで）には当たらない
    k = 27.5
    dz = -10.0 - xr                                             # 後ろの縁も 45° で絞る
    side = Polygon((-10, -5), (10, -5), (10, kz + k + 10), (xf, kz + k + xf), (xf, z0), (xr, z0), (xr, z1), (-10, z1 + dz), align=None)
    for s in (-1, 1):
        adds.append(slab_y(side, s * yi, s * yo))
    w = yi + 0.5
    adds.append(box(xr, xf, -w, w, z0, zb))                     # 袋の床
    adds.append(box(xr, xf, -w, w, zt, z1))                     # 袋の天井（ブリッジ）
    adds.append(box(xr, -p.sv_dead - c, -w, w, z0, z1))         # 袋の後ろの壁
    for s in (-1, 1):                                           # ひざサーボの側面を押さえる面
        adds.append(box(xr, xf, *sorted((s * (p.sv_hz + c), s * w)), z0, z1))
    t = 4.5 * math.sqrt(2)                                      # 背骨（45° の部分と垂直な部分。側板どうしをつなぐ）
    spine = Polygon((xr, z1 - 1), (xr, z1), (-10, z1 + dz), (-10, -16), (8, -16), (8, -18), (-4.5, -30.5),
                    (-4.5, z1 + (-4.5 - xr) - t), (xr + t, z1), (xr + t, z1 - 1), align=None)
    adds.append(slab_y(spine, -w, w))
    s = adds[0].fuse(*adds[1:]).clean()
    for sy in (-1, 1):
        # 補助側の出っ張りの逃げ（前へ抜ける溝）。左右どちらの脚でも使えるよう両側に付ける
        cuts.append(box(-p.bump_d1 - c, xf + 1, *sorted((sy * (p.sv_hz - 0.1), sy * (yi + 0.3))), kz - p.bump_hy - c, kz + p.bump_hy + c))
        # ひざサーボのケースねじ（M2）。駆動側 = 前の列、補助側 = 後ろの列を使う（サーボの穴と合う方）
        for x in (-p.scr_drv, -p.scr_idl):
            for sz in (-1, 1):
                cuts.append(cyl_y(1.1, *sorted((sy * (p.sv_hz - 1), sy * (yo + 1))), x, kz + sz * p.scr_y))
    return s.cut(*cuts).clean()


# ======================================================================
# すね（ひざサーボを一体型 U で包む）と足先 — 脚の面に対して左右対称
# ======================================================================
def tip_end(p):
    """すね先の丸棒の端の z（ひざの軸から）。ゴムの底の厚みだけ接地点より上。"""
    return -(p.L2 - p.cap_bottom)


@project.part(color="#6aa84f", desc="すね（一体型 U、ひざ側を上にして立てて印刷・ブリム推奨）", qty=4, fill=0.6)
def shank(p):
    """すね（ローカル座標: 原点=ひざ軸上の脚の面、β=0 で下向き）。"""
    L = p.web_r + p.web_t
    yo = p.horn_top + p.u_gap + p.arm_t
    M = frame((0, 0, 0), (0, 0, -1), (1, 0, 0), (0, -1, 0))
    adds, cuts = horn_arms(p, L)
    adds = [mv(s, M) for s in adds]
    cuts = [mv(s, M) for s in cuts]
    w, zt, zb = p.paddle, -p.web_r, -L
    adds.append(box(-w, w, -yo, yo, zb, zt))
    # ウェブの下を 45° で丸棒へ絞る（印刷でサポート不要に）
    adds.append(extrude(Plane.YZ * Polygon((-yo, zb), (yo, zb), (2, zb - (yo - 2)), (-2, zb - (yo - 2)), align=None), w, both=True))
    ze = tip_end(p)
    bar = cyl_z(p.tip_d / 2, ze, zb + 2, 0, 0)
    bar = chamfer(bar.edges().sort_by(Axis.Z)[0], 1.2)          # キャップへ入れやすくする面取り
    adds.append(bar)
    return adds[0].fuse(*adds[1:]).clean().cut(*cuts).clean()


@project.part(kind="purchased", mass_g=7.5, color="#222222", qty=4, desc="市販の椅子脚ゴムキャップ（内径 16・外径 22・高さ 28.5）。すね先に差し込む")
def foot_cap(p):
    zb = -p.L2
    f = cyl_z(p.cap_od / 2, zb, zb + p.cap_h, 0, 0)
    f = fillet(f.edges().sort_by(Axis.Z)[0], 1.5)
    return f - cyl_z(p.tip_d / 2 + 0.02, zb + p.cap_bottom, zb + p.cap_h + 1, 0, 0)


# ======================================================================
# 胴体（シャーシ・天板・電池ぶた）
# ======================================================================
def nose_x(p):
    return p.hip_x + p.sv_hz + p.nose_t                 # 鼻先（外転サーボ前壁の外面）


def roof_z(p):
    return p.sv_hy + p.bridge_gap + p.roof_t            # トンネルの天井の上面


def pi_posts(p):
    x_sd = p.pi_x0 + 85.0                              # SD カード側の端
    return [(x_sd - 3.5, sy * 24.5) for sy in (-1, 1)] + [(x_sd - 61.5, sy * 24.5) for sy in (-1, 1)]


DRV_C = (-43.0, 14.5)                                  # ドライバ基板の中心 (x, z)。側壁に縦置き
SW_C = (5.0, 20.0)                                     # 電源スイッチの穴の中心 (x, z)。左の側壁
BUCK_C = (39.0, 20.0)                                  # 降圧コンバータの中心 (x, z)。右の側壁
DRV_HOLES = [(DRV_C[0] + dx, DRV_C[1] + dz) for dx in (-18.5, 18.5) for dz in (-14.0, 14.0)]
IMU_C = (63.0, 0.0, -8.0)                              # IMU 基板の中心と下面（電池ぶたのナットから離すため高めに置く）
CAM_Z = 19.8                                           # カメラの下の取付穴の列の高さ（基板の下端が鼻の上面に当たらない高さ）
CAM_X = 14.5                                           # カメラの基板の裏面を鼻先から引っ込める量（レンズの先が覆いの縁より 2.5mm 奥）
HOOD_Y = 14.0                                          # カメラの覆いの内側の幅の半分（基板 25 + 余裕）
HOOD_T = 3.0                                           # 覆いの側壁の厚み
HOOD_GAP = 5.0                                         # 基板の上端から覆いの天井まで（フラットケーブルを折り返す空間）
LID_HOOKS = (-40.0, 40.0)                              # 天板の後ろの爪（y）
DOOR_HOOKS = (-11.0, 11.0)                             # 電池ぶたの後ろの爪（y）
DOOR_SCREW = (60.0, 0.0)                               # 電池ぶたのねじ (x, y)


def A_frames(p):
    """4 つの外転サーボの J 座標 → G（固定）。"""
    out = {}
    for leg, sx, sy in (("FL", 1, 1), ("FR", 1, -1), ("RL", -1, 1), ("RR", -1, -1)):
        S = np.diag([sx, sy, 1.0, 1.0])
        M = T(sx * p.hip_x, sy * p.abd_y, 0) @ S @ M_A()
        if np.linalg.det(M[:3, :3]) < 0:
            M = M @ FLIP_Y
        out[leg] = M
    return out


def hexagon(af):
    """二面幅 af の六角形（平らな面が ±X 側）"""
    r = af / math.sqrt(3)
    return Polygon(*[(r * math.cos(math.radians(30 + 60 * i)), r * math.sin(math.radians(30 + 60 * i))) for i in range(6)], align=None)


def cam_x(p):
    return nose_x(p) - CAM_X                            # カメラの基板の裏面


def hood_z(p):
    return CAM_Z + 21.9 + HOOD_GAP                      # 覆いの天井の下面


@project.part(color="#b8b8b8", desc="シャーシ（床・壁・外転サーボのトンネル・基板の柱・カメラ台と覆い）", qty=1, fill=0.45)
def chassis(p):
    """胴体。足し算の部品を先にまとめて結合し、穴や窓は最後にまとめて引く（OCC のブーリアンを安定させるため）"""
    bx, by, w, c = p.body_x, p.body_y, p.wall, p.clr
    nose, ny, zr = nose_x(p), p.nose_y, roof_z(p)
    s = box(-bx, bx, -by, by, p.floor_z, p.top_z) - box(-bx + w, bx - w, -by + w, by - w, p.floor_z + 3, p.top_z + 1)
    adds, cuts = [], []
    # 下側の左右の角を 45° で面取り（壁の厚みは保つ）。内転した太ももの逃げ
    ch, t = p.side_chamfer, p.side_chamfer + w * math.sqrt(2)
    zf = p.floor_z
    for sy in (-1, 1):
        band = [(sy * (by - t), zf), (sy * (by - ch), zf), (sy * by, zf + ch), (sy * by, zf + t)]
        adds.append(slab_x(band, -bx, bx))
        cuts.append(slab_x([(sy * (by - ch - 1), zf - 1), (sy * (by + 1), zf - 1), (sy * (by + 1), zf + ch + 1)], -bx - 1, bx + 1))
    # 鼻：外転サーボを左右から差し込むトンネル（天井つき）。外側へ続く棚でサーボの下を支える
    for sx in (-1, 1):
        x0, x1 = sorted((sx * (bx - w - 0.5), sx * nose))
        adds.append(box(x0, x1, -ny, ny, p.floor_z, zr))
        xa0, xa1 = sorted((sx * (p.hip_x - p.sv_hz), sx * (p.hip_x + p.sv_hz)))
        for sy in (-1, 1):
            zt, zs = -p.sv_hy - c, -p.sv_hy - c - 6.0
            yi, yo = sy * (ny - 0.5), sy * (p.abd_y - 2.0)
            yk = yo - sy * (zs - p.floor_z)                                              # 45° の斜面の下端
            adds.append(slab_x([(yi, p.floor_z), (yk, p.floor_z), (yo, zs), (yo, zt), (yi, zt)], xa0, xa1))
            # サーボの空間（天井はブリッジで刷るので、すき間を多めに）
            ya, yb = sorted((sy * (p.abd_y - p.sv_dead - c), sy * (p.abd_y + p.sv_free + 5)))
            x_f = sx * (p.hip_x + p.sv_hz + c)                                           # 駆動側（鼻先の側）の面
            x_b = sx * (p.hip_x - p.sv_hz - c)                                           # 補助側（胴体の側）の面
            cuts.append(box(*sorted((x_b, x_f)), ya, yb, -p.sv_hy - c, p.sv_hy + p.bridge_gap))
            # 補助側の出っ張り（1.9mm）が通る溝。横の口まで抜ける
            ya, yb = sorted((sy * (p.abd_y - p.bump_d1 - c), sy * (ny + 1)))
            cuts.append(box(*sorted((sx * (p.hip_x - p.bump_z - c - 0.3), x_b + sx * 0.1)), ya, yb, -p.bump_hy - c, p.bump_hy + c))
            # 外転サーボのコネクタを胴体内へ通す窓（前後壁）
            wx0, wx1 = sorted((sx * (bx - w - 0.5), sx * (bx + 0.5)))
            y0, y1 = sorted((sy * (ny + 0.2), sy * 27.0))
            cuts.append(box(wx0, wx1, y0, y1, -11.5, 11.5))
            # 抜け止めの M2×6（サーボ付属。鼻先から、深い座ぐりの底 = 壁 2mm で締める）
            yd = sy * (p.abd_y - p.scr_drv)
            for sz in (-1, 1):
                cuts.append(cyl_x(1.1, *sorted((sx * (p.hip_x + p.sv_hz - 0.5), sx * (nose + 1))), yd, sz * p.scr_y))
                cuts.append(cyl_x(2.4, *sorted((sx * (p.hip_x + p.sv_hz + 2.0), sx * (nose + 1))), yd, sz * p.scr_y))
    # カメラ台と覆い（鼻の上面に立てる）。カメラは鼻先より奥に入り、左右の壁・天井・鼻の上面で囲まれる
    zc = CAM_Z + 12.5 + 1.9                                                             # 台の上端（これより上は背面コネクタ）
    xb = cam_x(p)
    xm = xb - 2.0                                                                        # 台の面。基板はボスで 2mm 浮かす（裏の部品の逃げ）
    zh, yh = hood_z(p), HOOD_Y + HOOD_T
    xr = xm - 6.0                                                                        # 天井の後ろの端
    adds.append(box(xm - 4.0, xm, -HOOD_Y - 0.5, HOOD_Y + 0.5, zr - 1.0, zc))
    for sy in (-1, 1):
        # 側壁。後ろは 45° の斜面で鼻の上面へ下ろす（後ろからの力の支え。ケーブルの左右も守る）
        zt = zh + 2.5
        xe = bx + 1.5                                                                    # 斜面の裾（胴体の壁の手前）
        side = Polygon((nose, zr - 0.5), (nose, zt), (xr, zt), (xe, zt - (xr - xe)), (xe, zr - 0.5), align=None)
        adds.append(slab_y(side, *sorted((sy * HOOD_Y, sy * yh))))
        for dz in (0.0, 12.5):
            adds.append(cyl_x(1.9, xm - 1.0, xb, sy * 10.5, CAM_Z + dz))
            cuts.append(cyl_x(0.85, xm - 3.2, xb + 0.1, sy * 10.5, CAM_Z + dz))           # M2 タッピング（深さ 5）
    adds.append(box(xr, nose, -HOOD_Y - 0.5, HOOD_Y + 0.5, zh, zh + 2.5))                 # 天井（幅 28mm のブリッジ）
    # 天板：前の 2 本の柱にナットを横から差し込む溝
    for sy in (-1, 1):
        x, y = bx - 6, sy * (by - 6)
        adds.append(box(x - 4.9, bx - w + 0.5, *sorted((y - sy * 7.5, sy * (by - w + 0.5))), p.floor_z + 2.5, p.top_z))
        cuts.append(cyl_z(1.7, p.top_z - 12, p.top_z + 0.1, x, y))
        zn = p.top_z - 5.0 - p.nut_t
        cuts.append(Pos(x, y, zn) * extrude(hexagon(p.nut_af), p.nut_t))
        cuts.append(box(x - p.nut_af / 2, x + p.nut_af / 2, *sorted((y, y - sy * 9)), zn, zn + p.nut_t))
    # 天板の後ろの爪が入る穴
    for y in LID_HOOKS:
        cuts.append(box(-bx - 0.5, -bx + w + 0.5, y - 5.3, y + 5.3, p.top_z - 5.6, p.top_z - 2.8))
    # ラズパイの柱（M2.5 タッピング）・IMU の台
    posts = [(x, y, 3.5, 4.0) for (x, y) in pi_posts(p)]
    posts += [(IMU_C[0], sy * 9.0, 3.0, IMU_C[2]) for sy in (-1, 1)]
    for (x, y, r, ztop) in posts:
        adds.append(cyl_z(r, p.floor_z + 2.5, ztop, x, y))
        cuts.append(cyl_z(1.15, ztop - 6.0, ztop + 0.1, x, y))
    # ドライバ基板の受け（側壁から 4mm 出るボス。下は 45° で壁へ = サポート不要）
    for sy in (-1, 1):
        yw = sy * (by - w)
        for (x, z) in DRV_HOLES:
            yi = yw - sy * 4.0
            adds.append(box(x - 3.5, x + 3.5, *sorted((yw + sy * 0.5, yi)), z - 3.5, z + 3.5))
            adds.append(slab_x([(yw + sy * 0.5, z - 3.5), (yi, z - 3.5), (yw + sy * 0.5, z - 8.0)], x - 3.5, x + 3.5))
            cuts.append(cyl_y(1.15, *sorted((yi - sy * 0.1, yw + sy * 1.0)), x, z))           # M2.5 タッピング（深さ 5）
    # 電池の出し入れ口と、ふたの爪の切り欠き・ナットの座（ナットは胴体の中から落とし込む）
    cuts.append(box(-54.0, 54.0, -18.0, 18.0, p.floor_z - 0.1, p.floor_z + 3.1))
    for y in DOOR_HOOKS:
        cuts.append(box(-60.5, -53.0, y - 5.3, y + 5.3, p.floor_z - 0.1, p.floor_z + 3.1))
    dx, dy = DOOR_SCREW
    adds.append(cyl_z(5.2, p.floor_z + 2.5, p.floor_z + 2.4 + 2.6, dx, dy))
    cuts.append(Pos(dx, dy, p.floor_z + 2.4) * extrude(hexagon(p.nut_af), 4.0))
    cuts.append(cyl_z(1.7, p.floor_z - 0.1, p.floor_z + 3.0, dx, dy))
    # 電源スイッチ（左側壁）・後ろ壁の窓（LAN・通気）・カメラのフラットケーブル（前壁）
    cuts.append(teardrop_y(6.25, by - w - 0.5, by + 0.5, SW_C[0], SW_C[1]))                  # Φ12.5（涙形）
    cuts.append(slab_x([(-27, zr + 1.5), (27, zr + 1.5), (27, 22), (19, 30), (-19, 30), (-27, 22)], -bx - 0.5, -bx + w + 0.5))
    cuts.append(box(bx - w - 0.5, bx + 0.5, -9.5, 9.5, zr + 1.5, zr + 4.5))
    return s.fuse(*adds).clean().cut(*cuts).clean()


@project.part(color="#909090", desc="電池ぶた（後ろの爪 2 つ ＋ 前の M3×8 皿ねじ 1 本）", qty=1, fill=0.6)
def battery_door(p):
    z0, zf = p.floor_z - 3.0, p.floor_z
    s = box(-63, 66, -24, 24, z0, zf)
    for y in DOOR_HOOKS:
        s += box(-60.1, -57.1, y - 5, y + 5, zf - 0.5, zf + 5.6)                  # 爪の柱（床の切り欠きを通る）
        s += box(-62.4, -57.1, y - 5, y + 5, zf + 3.3, zf + 5.6)                  # 爪（床の上面に掛かる）
    x, y = DOOR_SCREW
    s -= cyl_z(1.7, z0 - 0.1, zf + 0.1, x, y)
    s -= Pos(x, y, z0 - 0.01) * Cone(3.3, 1.7, 1.6, align=MIN)                    # 皿ねじの座
    s -= box(45, 52, -24.1, -18, z0 - 0.1, z0 + 1.5) + box(45, 52, 18, 24.1, z0 - 0.1, z0 + 1.5)   # 指をかける切り欠き
    return s


@project.part(color="#d0d0d0", desc="天板（通気スリット。後ろの爪 2 つ ＋ 前の M3×10 2 本）", qty=1, fill=0.5, print_rotation=(180, 0, 0))
def top_cover(p):
    bx, by, w, zt = p.body_x, p.body_y, p.wall, p.top_z
    s = box(-bx, bx, -by, by, zt, zt + 2.5)
    for y in LID_HOOKS:
        s += box(-bx + w + 0.3, -bx + w + 3.3, y - 5, y + 5, zt - 5.4, zt + 0.5)
        s += box(-bx + 0.4, -bx + w + 3.3, y - 5, y + 5, zt - 5.4, zt - 3.1)
    for i in range(-4, 5):
        s -= box(i * 12 - 2.5, i * 12 + 2.5, -30, 30, zt - 1, zt + 4)
    for sy in (-1, 1):
        s -= cyl_z(1.7, zt - 1, zt + 4, bx - 6, sy * (by - 6))
    return s


# ---- 試し刷り用（本番の前に、はめ合いを確かめる小片）
@project.part(color="#c9b458", desc="試し刷り: 外転サーボのトンネルの口（片側）とすね先の丸棒", qty=0, fill=0.45)
def fit_gauge(p):
    s = chassis(p) & box(81.0, 126.0, 0.0, 40.0, p.floor_z + 8.0, roof_z(p))
    z0 = p.floor_z + 8.0
    pin = cyl_z(p.tip_d / 2, z0 + 2.5, z0 + 20.0, 70.0, 12.0)
    pin = chamfer(pin.edges().sort_by(Axis.Z)[-1], 1.2)
    return s + box(60.0, 84.0, 4.0, 20.0, z0, z0 + 3.0) + pin


# ======================================================================
# 姿勢 → 全部品の配置（運動学）
# ======================================================================
LEGS = {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}


def leg_mats(p, leg, q):
    """脚の各リンクの変換行列（正準脚座標 L → G）。q=(γ, α, β) [度]"""
    sx, sy = LEGS[leg]
    g, a, b = q
    PA = T(sx * p.hip_x, sy * p.abd_y, 0)
    SA = np.diag([sx, sy, 1.0, 1.0])
    SL = np.diag([1.0, sy, 1.0, 1.0])
    base_A = PA @ SA
    base_L = PA @ SL
    Mh = base_L @ Rx(g)
    Mt = Mh @ Ry(a)
    Ms = Mt @ T(0, 0, -p.L1) @ Ry(-b) @ T(0, 0, p.L1)
    return dict(base_A=base_A, sh=base_A @ Rx(g), hipf=Mh, thigh=Mt, shank=Ms)


def foot_point(p, leg, q):
    m = leg_mats(p, leg, q)
    return apply(m["shank"], [(0, p.leg_y - hmid(p), -p.L1 - p.L2)])[0]


def _proper(M):
    return M @ FLIP_Y if np.linalg.det(M[:3, :3]) < 0 else M


def _proper_x(M):
    """x 方向に対称な部品（肩）用"""
    return M @ FLIP_X if np.linalg.det(M[:3, :3]) < 0 else M


@project.layout
def layout(p, pose):
    insts = []
    for leg in LEGS:
        q = pose.get(leg, (0, 45, 90))
        m = leg_mats(p, leg, q)
        insts.append(Inst(f"{leg}_A", "servo", _proper(m["base_A"] @ M_A()), leg))
        insts.append(Inst(f"{leg}_A_screws", "horn_screws", _proper(m["sh"] @ M_A()), leg + "_sh"))
        insts.append(Inst(f"{leg}_H_screws", "horn_screws", _proper(m["thigh"] @ M_H(p)), leg + "_th"))
        insts.append(Inst(f"{leg}_K_screws", "horn_screws", _proper(m["shank"] @ M_K(p)), leg + "_sk"))
        insts.append(Inst(f"{leg}_A_plug", "servo_plug", _proper(m["base_A"] @ M_A()), leg))
        insts.append(Inst(f"{leg}_shoulder", "shoulder", _proper_x(m["sh"]), leg + "_sh"))
        insts.append(Inst(f"{leg}_H", "servo", _proper(m["hipf"] @ M_H(p)), leg))
        insts.append(Inst(f"{leg}_H_plug", "servo_plug", _proper(m["hipf"] @ M_H(p)), leg))
        insts.append(Inst(f"{leg}_thigh", "thigh", _proper(m["thigh"] @ T(0, p.leg_y, 0)), leg + "_th"))   # 脚の面で左右対称
        insts.append(Inst(f"{leg}_K", "servo", _proper(m["thigh"] @ M_K(p)), leg))
        insts.append(Inst(f"{leg}_K_plug", "servo_plug", _proper(m["thigh"] @ M_K(p)), leg))
        Mloc = m["shank"] @ T(0, p.leg_y - hmid(p), -p.L1)      # すね・足先は脚の面で左右対称
        insts.append(Inst(f"{leg}_shank", "shank", _proper(Mloc), leg + "_sk"))
        insts.append(Inst(f"{leg}_foot", "foot_cap", _proper(Mloc), leg + "_sk"))
        insts.append(Inst(f"{leg}_hw_hip", "hw_hip", _proper(m["sh"] @ T(0, 14.0, 7.0)), leg + "_sh"))
        insts.append(Inst(f"{leg}_hw_thigh", "hw_thigh", _proper(m["thigh"] @ T(-10.0, p.leg_y, -48.0)), leg + "_th"))
        insts.append(Inst(f"{leg}_hw_calf", "hw_calf", _proper(m["shank"] @ T(0, p.leg_y - hmid(p), -p.L1)), leg + "_sk"))
    insts += [Inst("chassis", "chassis", np.eye(4), "body"),
              Inst("top_cover", "top_cover", np.eye(4), "body"),
              Inst("camera", "camera", T(cam_x(p), 0, CAM_Z), "body"),
              Inst("camera_view", "camera_view", T(cam_x(p), 0, CAM_Z), "body"),
              Inst("battery", "battery", np.eye(4), "body"),
              Inst("pi4", "pi4", np.eye(4), "body"),
              Inst("usb_plugs", "usb_plugs", np.eye(4), "body"),
              Inst("usbc_plug", "usbc_plug", np.eye(4), "body"),
              Inst("driver_L", "driver_board", T(DRV_C[0], p.body_y - p.wall - 4.0, DRV_C[1]), "body"),
              Inst("driver_R", "driver_board", T(DRV_C[0], -(p.body_y - p.wall - 4.0), DRV_C[1]) @ Rz(180), "body"),
              Inst("buck", "buck", T(BUCK_C[0], -(p.body_y - p.wall), BUCK_C[1]) @ Rz(180), "body"),
              Inst("power_sw", "power_sw", T(SW_C[0], p.body_y - p.wall, SW_C[1]) @ Rz(180), "body"),
              Inst("battery_door", "battery_door", np.eye(4), "body"),
              Inst("imu", "imu", T(*IMU_C), "body"),
              Inst("misc", "misc_mass", T(0, 0, 5.0), "body")]
    return insts


# 姿勢：脚先を股の真下に置く逆運動学
def ik(p, x, z):
    """脚の面内で、股を原点とした足先 (x 前, z 上) → (α, β)。"""
    L1, L2 = p.L1, p.L2
    d = math.hypot(x, z)
    c = (L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2)
    b = 180 - math.degrees(math.acos(max(-1, min(1, c))))
    ca = (L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d)
    a0 = math.degrees(math.acos(max(-1, min(1, ca))))
    phi = math.degrees(math.atan2(-x, -z))          # 真下から後ろ向きを＋
    return phi + a0, b


def pose_all(p, x, z, g=0.0, desc=""):
    a, b = ik(p, x, z)
    d = {leg: (g, a, b) for leg in LEGS}
    d["_desc"] = desc
    return d


def _left_only(pose, desc):
    """左の脚だけ外転させ、右は 0° に戻す（脚と胴体のすき間を見るため。右は左右対称で同じ結果）"""
    out = dict(pose)
    for leg in ("FR", "RR"):
        g, a, b = out[leg]
        out[leg] = (0.0, a, b)
    out["_desc"] = desc
    return out


H_STAND = 150.0
X_STAND = -17.0        # 立ち姿勢で足先を股の真下より後ろに置く量（ひざが後ろ向きで重心が後ろに寄るため。制御の x_shift）
project.poses = {
    "stand": pose_all(p, X_STAND, -H_STAND, desc="立つ（股の高さ 150mm、足先は股より 17mm 後ろ）"),
    "crouch": pose_all(p, 0, -95, desc="しゃがむ（股の高さ 95mm）"),
    "low": pose_all(p, 0, -70, desc="伏せに近い姿勢（股の高さ 70mm）"),
    "reach_fwd": pose_all(p, 70, -125, desc="脚を前へ大きく出す"),
    "reach_back": pose_all(p, -70, -125, desc="脚を後ろへ大きく引く"),
    "abd_out": pose_all(p, X_STAND, -H_STAND, g=30, desc="外転 +30°（足を外へ）"),
    "abd_in": _left_only(pose_all(p, X_STAND, -H_STAND, g=-30), "左脚だけ外転 −30°（足を内へ。両側同時だと足どうしが当たる）"),
    "abd_out_crouch": pose_all(p, 0, -95, g=30, desc="しゃがんで外転 +30°"),
    "abd_in_crouch": _left_only(pose_all(p, 0, -95, g=-30), "しゃがんで左脚だけ外転 −30°"),
    "abd_out_low": pose_all(p, 0, -70, g=12, desc="伏せで外転 +12°（低い姿勢ではひざサーボが胴の横に来るため ±12° まで）"),
    "abd_in_low": _left_only(pose_all(p, 0, -70, g=-12), "伏せで左脚だけ外転 −12°"),
}
af, bf = ik(p, 60 + X_STAND, -135)
ab, bb = ik(p, -60 + X_STAND, -140)
project.poses["trot"] = {"FL": (0, af, bf), "RR": (0, af, bf), "FR": (0, ab, bb), "RL": (0, ab, bb),
                         "_desc": "速歩の両端（対角の脚が前後に開く）"}
af2, bf2 = ik(p, -75, -120)
ab2, bb2 = ik(p, 75, -120)
project.poses["legs_meet"] = {"FL": (0, af2, bf2), "FR": (0, af2, bf2), "RL": (0, ab2, bb2), "RR": (0, ab2, bb2),
                              "_desc": "前脚を後ろへ・後脚を前へ（前後の脚が最も近づく）"}
# 関節の可動範囲（この範囲の角をすべて姿勢として検査する）。γ=外転, α=股, β=ひざ [度]
JOINT_LIMITS = {"abd": (-30.0, 30.0), "hip": (-95.0, 95.0), "knee": (-15.0, 155.0)}
project.poses["knee_straight"] = {leg: (0, 10, 5) for leg in LEGS} | {"_desc": "ひざをほぼ伸ばす"}
project.poses["knee_back"] = {leg: (0, 45, JOINT_LIMITS["knee"][0]) for leg in LEGS} | {"_desc": "ひざを逆に −15°"}
project.poses["knee_fold"] = {leg: (0, 45, JOINT_LIMITS["knee"][1]) for leg in LEGS} | {"_desc": "ひざを 155° まで曲げる"}
project.poses["hip_fwd_max"] = {leg: (0, JOINT_LIMITS["hip"][0], 120) for leg in LEGS} | {"_desc": "太ももを前へ 95°"}
project.poses["hip_back_max"] = {leg: (0, JOINT_LIMITS["hip"][1], 140) for leg in LEGS} | {"_desc": "太ももを後ろへ 95°・ひざ 140°"}

project.pose_render = ["stand", "crouch", "low", "trot", "abd_out", "abd_in_crouch", "legs_meet", "hip_back_max"]
project.pose_ignore = [("servo", "servo_plug")]
project.renders = [
    {"name": "stand_iso", "pose": "stand", "view": "iso"},
    {"name": "stand_side", "pose": "stand", "view": "side"},
    {"name": "stand_front", "pose": "stand", "view": "front"},
    {"name": "inside_top", "pose": "stand", "view": "top", "hide": ["top_cover"]},
    {"name": "inside_iso", "pose": "stand", "view": "iso", "hide": ["top_cover"], "ghost": ["chassis", "battery_door"]},
    {"name": "crouch_iso", "pose": "crouch", "view": "iso"},
    {"name": "trot_iso", "pose": "trot", "view": "iso"},
]


# ======================================================================
# 独自の検査
# ======================================================================
GRAV = 9.81


@project.check("重心と支持")
def check_com(ctx):
    p = ctx.p
    insts = ctx.layout("stand")
    m, com, _ = ctx.mass_properties(insts)
    feet = {leg: foot_point(p, leg, project.poses["stand"][leg]) for leg in LEGS}
    xy = {k: v[:2] for k, v in feet.items()}
    # 支持多角形（4 脚）の内側までの最短距離
    poly = [xy["FL"], xy["FR"], xy["RR"], xy["RL"]]
    c = com[:2]

    def dist_line(pt, a, b):
        a, b, pt = map(np.asarray, (a, b, pt))
        t = np.clip(np.dot(pt - a, b - a) / np.dot(b - a, b - a), 0, 1)
        return float(np.linalg.norm(pt - (a + t * (b - a))))
    margin = min(dist_line(c, poly[i], poly[(i + 1) % 4]) for i in range(4))
    d1 = dist_line(c, xy["FL"], xy["RR"])
    d2 = dist_line(c, xy["FR"], xy["RL"])
    ok = margin > 40 and max(d1, d2) < 10
    return {"ok": ok,
            "summary": f"総質量 {m:.0f} g、重心 ({com[0]:.1f}, {com[1]:.1f}, {com[2]:.1f}) mm。4 脚の支持多角形の内側 {margin:.0f} mm、"
                       f"速歩の対角線からのずれ {d1:.1f} / {d2:.1f} mm",
            "details": [f"足先の位置（立ち姿勢）: " + ", ".join(f"{k}=({v[0]:.0f}, {v[1]:.0f}, {v[2]:.0f})" for k, v in feet.items()),
                        f"重心の高さは地面から {com[2] + H_STAND + 0:.0f} mm（股の高さ {H_STAND:.0f} mm）"]}


def joint_torques(p, leg, q, F_up):
    """足先に上向きの力 F_up [N] が働くときの関節トルク [N·m]（ヤコビアンの転置）。"""
    eps = 1e-3
    J = np.zeros((3, 3))
    f0 = foot_point(p, leg, q)
    for i in range(3):
        dq = list(q)
        dq[i] += math.degrees(eps)
        J[:, i] = (foot_point(p, leg, tuple(dq)) - f0) / 1000.0 / eps     # m/rad
    return J.T @ np.array([0, 0, F_up])


@project.check("関節トルク")
def check_torque(ctx):
    p = ctx.p
    m, _, _ = ctx.mass_properties(ctx.layout("stand"))
    W = m / 1000 * GRAV
    stall, rated = 30 * 0.0981, 10 * 0.0981
    rows = [["姿勢", "状況", "足 1 本の力 N", "外転 N·m", "股 N·m", "ひざ N·m", "最大/定格", "最大/停動"]]
    worst_r, worst_s = 0, 0
    for pname in ("stand", "crouch", "trot"):
        q = project.poses[pname]["FL"]
        for label, F in (("静止 4 脚", W / 4), ("速歩 2 脚 ×2（衝撃込み）", W / 2 * 2.0)):
            tau = np.abs(joint_torques(p, "FL", q, F))
            r, s = tau.max() / rated, tau.max() / stall
            if "速歩" in label:
                worst_s = max(worst_s, s)
            else:
                worst_r = max(worst_r, r)
            rows.append([pname, label, f"{F:.1f}", f"{tau[0]:.2f}", f"{tau[1]:.2f}", f"{tau[2]:.2f}", f"{r:.0%}", f"{s:.0%}"])
    ok = worst_r < 0.7 and worst_s < 0.6
    return {"ok": ok, "table": rows,
            "summary": f"体重 {W:.1f} N。静止時の最大は定格の {worst_r:.0%}、速歩の衝撃込みの最大は停動トルクの {worst_s:.0%}"
                       f"（STS3215 12V: 定格 {rated:.2f} N·m / 停動 {stall:.2f} N·m）"}


@project.check("電源と稼働時間の目安")
def check_power(ctx):
    p = ctx.p
    m, _, _ = ctx.mass_properties(ctx.layout("stand"))
    W = m / 1000 * GRAV
    Kt = 11 * 0.0981            # N·m/A（データシート 11 kg·cm/A）
    I_hold = 0
    for leg in LEGS:
        tau = np.abs(joint_torques(p, leg, project.poses["stand"][leg], W / 4))
        I_hold += float(np.sum(tau / Kt)) + 3 * 0.18 * 0.3
    P_stand = I_hold * 11.1 + 7.5 / 0.9
    P_walk = P_stand * 2.2
    Wh = 11.1 * 2.2 * 0.8
    return {"ok": True,
            "summary": f"立って保持 約 {P_stand:.0f} W → 約 {Wh / P_stand * 60:.0f} 分、歩行 約 {P_walk:.0f} W → 約 {Wh / P_walk * 60:.0f} 分（3S 2200mAh の 80% を使う想定）",
            "details": [f"立ち姿勢でのサーボ保持電流の合計 約 {I_hold:.1f} A（トルク÷トルク定数 + 無負荷電流の一部）",
                        "サーボの瞬間最大は 1 個 2.7A。12 個同時の最悪値は 30A 超なので、電池は 40C 以上・XT60 配線を推奨"]}


# ---- 組立の経路：部品を差し込む向きに動かし、途中で引っかからないかを調べる
def _assembly_steps(p):
    """(説明, 動かす部品, 相手, [差し込む前 → 完了 の変換]) の列。脚はまっすぐ下（全関節 0）で調べる"""
    def slide(dx, dy, dz, n=12):
        return [T(dx * k / n, dy * k / n, dz * k / n) for k in range(n, -1, -1)]

    def hook(px, pz, sign, tilt, back, n=8):
        """後ろの爪を引っかけてから回して閉じる（後ろの縁 (px, pz) を支点に tilt 度から 0 度へ）"""
        rot = [T(px, 0, pz) @ Ry(sign * tilt * k / n) @ T(-px, 0, -pz) for k in range(n, -1, -1)]
        return [T(back * k / 4, 0, 0) @ rot[0] for k in (4, 3, 2, 1)] + rot
    S = []
    for leg in ("FL", "RR"):
        sy = LEGS[leg][1]
        def n(*a, _l=leg):
            return [f"{_l}_{x}" for x in a]
        S += [(f"{leg} ひざサーボ → 太もも（前から）", n("K", "K_plug"), n("thigh"), slide(60, 0, 0)),
              (f"{leg} すね → ひざサーボ（下から）", n("shank", "foot"), n("K", "K_plug", "thigh"), slide(0, 0, -45)),
              (f"{leg} 太もも → 股サーボ（下から）", n("thigh", "K", "K_plug", "shank"), n("H", "H_plug"), slide(0, 0, -45)),
              (f"{leg} 肩 → 外転サーボ（外側から）", n("shoulder"), n("A", "A_plug"), slide(0, sy * 50, 0)),
              (f"{leg} 股サーボ＋脚 → 肩の袋（下から）", n("H", "H_plug", "H_screws", "thigh", "K", "K_plug", "shank"),
               n("shoulder", "A", "A_plug", "A_screws"), slide(0, 0, -30)),
              (f"{leg} 脚ひと組 → 胴体のトンネル（横から）",
               n("A", "shoulder", "A_screws", "H", "thigh", "K", "shank", "foot"), ["chassis", "top_cover"], slide(0, sy * 55, 0))]
    S += [("電池 → 胴体（下から）", ["battery"], ["chassis", "pi4"], slide(0, 0, -30)),
          ("電池ぶた（爪を掛けて回す）", ["battery_door"], ["chassis", "battery"], hook(-63.0, p.floor_z, 1, 8, 2.6)),
          ("天板（爪を掛けて回す）", ["top_cover"], ["chassis", "pi4", "driver_L", "driver_R", "buck", "power_sw"], hook(-p.body_x, p.top_z, -1, 10, 4.0)),
          ("カメラ → 覆いの中（前から）", ["camera"], ["chassis"], slide(40, 0, 0)),
          ("ラズパイ（USB を差したまま上から）", ["pi4", "usb_plugs", "usbc_plug"], ["chassis", "battery", "driver_L", "driver_R", "buck"], slide(0, 0, 40))]
    return S


@project.check("組立の経路（差し込みの途中の干渉）")
def check_assembly(ctx):
    from kenzu.assembly import CollisionWorld
    from kenzu.geom import to_mesh
    p = ctx.p
    by = {i.name: i for i in ctx.layout({leg: (0, 0, 0) for leg in LEGS})}
    world = CollisionWorld({n: to_mesh(s, tol=0.02, ang=0.1) for n, s in ctx.shapes.items() if ctx.project.parts[n].kind != "mass"})
    rows, ok = [["手順", "状態の数", "最大の重なり mm³", "判定"]], True
    for label, mov, fix, states in _assembly_steps(p):
        worst = 0.0
        F = [world.placed(by[f]) for f in fix]
        for S in states:
            for m in mov:
                A = world.placed(Inst(m, by[m].part, S @ by[m].M))
                for f in F:
                    worst = max(worst, (A ^ f).volume())
        good = worst < 1.0
        ok &= good
        rows.append([label, len(states), f"{worst:.2f}", "OK" if good else "引っかかる"])
    return {"ok": ok, "table": rows, "summary": f"{len(rows) - 1} 手順すべて、引っかからずに差し込める" if ok else
            "引っかかる手順: " + ", ".join(r[0] for r in rows[1:] if r[3] != "OK")}


def _bending(poly, wall=1.26, core=0.3):
    """断面の図心まわりの断面係数 [mm³]（x 軸まわり, y 軸まわり）。壁 3 周 + 中身は剛性 core 倍とみなす"""
    def second(g):
        A = Sx = Sy = Ixx = Iyy = 0.0
        for pg in (g.geoms if hasattr(g, "geoms") else [g]):
            if pg.is_empty or pg.geom_type != "Polygon":
                continue
            for ring, sgn in [(pg.exterior, 1)] + [(h, -1) for h in pg.interiors]:
                c = np.array(ring.coords)
                x, y, X, Y = c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1]
                k = x * Y - X * y
                a = k.sum() / 2
                s = sgn * np.sign(a)
                A += s * a
                Sx += s * ((x + X) * k).sum() / 6
                Sy += s * ((y + Y) * k).sum() / 6
                Iyy += s * ((x * x + x * X + X * X) * k).sum() / 12
                Ixx += s * ((y * y + y * Y + Y * Y) * k).sum() / 12
        return np.array([A, Sx, Sy, Ixx, Iyy])
    v = second(poly) - (1 - core) * second(poly.buffer(-wall))
    cx, cy = v[1] / v[0], v[2] / v[0]
    Ixx, Iyy = v[3] - v[0] * cy ** 2, v[4] - v[0] * cx ** 2
    x0, y0, x1, y1 = poly.bounds
    return Ixx / max(y1 - cy, cy - y0), Iyy / max(x1 - cx, cx - x0)


@project.check("積層方向の曲げ強さの目安")
def check_strength(ctx):
    """層がはがれる向きの曲げ応力を、サーボの停動トルクがそのままかかった場合で見積もる（はりの式、応力集中は含まない）"""
    from kenzu.geom import section_z, to_mesh
    p = ctx.p
    M = 30 * 98.1                                                       # N·mm
    limit = 12.0                                                        # MPa（PLA の層間強さ 約 25〜30 の半分以下）
    cases = [("shoulder", "肩（腕と塔のつけ根）", (13.0, 15.0, 19.0, 21.0), lambda z: 1.0),
             ("thigh", "太もも（股の下〜ひざの上）", (-24.0, -32.0, -45.0, -55.0, -70.0, -80.0), lambda z: 1.0),
             ("shank", "すね（丸棒の上の端）", (-44.5, -60.0, -75.0), lambda z: (p.L2 + z) / p.L2)]
    rows, worst = [["部品", "断面の高さ z mm", "前後の曲げ MPa", "左右の曲げ MPa"]], 0.0
    for n, label, zs, f in cases:
        m = to_mesh(ctx.shapes[n])
        for z in zs:
            Zx, Zy = _bending(section_z(m, z))
            a, b = M * f(z) / Zy, M * f(z) / Zx
            worst = max(worst, a, b)
            rows.append([label, f"{z:.1f}", f"{a:.1f}", f"{b:.1f}"])
    return {"ok": worst < limit, "table": rows,
            "summary": f"停動トルク {M / 1000:.2f} N·m がかかったときの最大は約 {worst:.1f} MPa（目安の上限 {limit:.0f} MPa。PLA の層間強さ 約 25〜30 MPa の半分以下）。"
                       "壁 3 周・中身の剛性 30% と仮定したはりの計算で、衝撃や応力集中は含みません"}


@project.check("印刷量の目安")
def check_print(ctx):
    rows = [["部品", "個数", "1 個 g", "合計 g", "材料"]]
    tot = {"PLA": 0.0, "TPU": 0.0}
    for n, d in ctx.project.parts.items():
        if d.kind != "printed" or n not in ctx.part_mass or d.qty == 0:
            continue
        g = ctx.part_mass[n]
        rows.append([n, d.qty, f"{g:.0f}", f"{g * d.qty:.0f}", d.material])
        tot[d.material] = tot.get(d.material, 0) + g * d.qty
    hours = tot["PLA"] / 18 + tot["TPU"] / 6
    return {"ok": True, "table": rows,
            "summary": f"PLA/PETG 約 {tot['PLA']:.0f} g、TPU 約 {tot['TPU']:.0f} g。印刷時間の目安 約 {hours:.0f} 時間（Bambu 標準設定の概算）"}


# ======================================================================
# シミュレーション用（URDF / MJCF）:  python -m kenzu urdf projects/quadruped/project.py
# ======================================================================
# 関節の向きは Unitree（Go1/Go2）や legged_gym・Isaac Lab のひな形と同じにする:
#   {脚}_hip_joint   軸 +x（全脚共通。+ で左へ傾く → 左脚は外、右脚は内へ）   設計の γ との関係: 左 = γ、右 = −γ
#   {脚}_thigh_joint 軸 +y（+ でひざが後ろへ）                                  = α
#   {脚}_calf_joint  軸 +y（− でひざが曲がる。まっすぐで 0）                     = −β
# 全関節 0 で脚はまっすぐ下。リンクの座標軸は全関節 0 のとき台座と同じ向き（x 前・y 左・z 上）。
from kenzu.robot import Collision, Joint, RobotSpec, Site    # noqa: E402

STALL = 30 * 0.0981            # N·m（STS3215 12V の停動トルク 30 kg·cm）
W_NOLOAD = math.radians(60) / 0.222    # rad/s（無負荷 0.222 s/60° @12V）
SERVO = dict(effort=STALL, velocity=W_NOLOAD, damping=0.1, friction=0.1, armature=0.003, kp=10.0, kv=0.2)


def _robot_joints(p):
    r = math.radians
    lim = JOINT_LIMITS
    J = []
    for leg, (sx, sy) in LEGS.items():
        J += [Joint(f"{leg}_hip_joint", "base", f"{leg}_hip", (sx * p.hip_x, sy * p.abd_y, 0), (1, 0, 0),
                    lower=r(lim["abd"][0]), upper=r(lim["abd"][1]), **SERVO),
              Joint(f"{leg}_thigh_joint", f"{leg}_hip", f"{leg}_thigh", (0, sy * (p.leg_y - hmid(p)), 0), (0, 1, 0),
                    lower=r(lim["hip"][0]), upper=r(lim["hip"][1]), **SERVO),
              Joint(f"{leg}_calf_joint", f"{leg}_thigh", f"{leg}_calf", (0, 0, -p.L1), (0, 1, 0),
                    lower=-r(lim["knee"][1]), upper=-r(lim["knee"][0]), **SERVO),
              Joint(f"{leg}_foot_fixed", f"{leg}_calf", f"{leg}_foot", (0, 0, -(p.L2 - p.foot_r)), type="fixed",
                    dont_collapse=True)]
    return J


def _link_of(inst):
    n, g = inst.name, inst.group
    if g == "body":
        return "base"
    leg = n[:2]
    if n == f"{leg}_A":
        return "base"                      # 外転サーボの本体は胴体に固定
    if n == f"{leg}_H" or g == f"{leg}_sh":
        return f"{leg}_hip"                # 肩と股サーボの本体
    if n == f"{leg}_K" or g == f"{leg}_th":
        return f"{leg}_thigh"              # 太ももとひざサーボの本体
    if n == f"{leg}_foot":
        return f"{leg}_foot"
    if g == f"{leg}_sk":
        return f"{leg}_calf"
    return None


def _box(link, x0, x1, y0, y1, z0, z1, name=""):
    return Collision(link, "box", (x1 - x0, y1 - y0, z1 - z0), ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), name)


def _robot_collisions(p):
    """衝突形状（強化学習で速く・安定に計算できる箱と球）。リンク座標・全関節 0 のとき。"""
    bx, by = p.body_x, p.body_y
    nose = nose_x(p)
    C = [_box("base", -bx, bx, -by, by, p.floor_z - 3.0, p.top_z + 2.5, "base_body"),
         _box("base", bx, nose, -(p.abd_y + p.sv_free), p.abd_y + p.sv_free, p.floor_z, roof_z(p), "base_front"),
         _box("base", -nose, -bx, -(p.abd_y + p.sv_free), p.abd_y + p.sv_free, p.floor_z, roof_z(p), "base_rear"),
         _box("base", cam_x(p) - 8.0, nose, -HOOD_Y - HOOD_T, HOOD_Y + HOOD_T, roof_z(p), hood_z(p) + 2.5, "base_camera")]
    xo = p.horn_top + p.u_gap + p.arm_t                                # 一体型 U の腕の外面（肩・太もも・すね共通）
    for leg, (sx, sy) in LEGS.items():
        def xs(a, b):
            return tuple(sorted((sx * a, sx * b)))

        def ys(a, b):
            return tuple(sorted((sy * a, sy * b)))
        C += [_box(f"{leg}_hip", *xs(-xo, xo), *ys(-p.arm_r, p.web_r + p.sh_web_t), -16.0, 16.0, f"{leg}_hip_u"),
              _box(f"{leg}_hip", *xs(-xo, xo), *ys(11.0, p.leg_y + p.sv_hz + 3.0), 16.0, p.sh_top, f"{leg}_hip_bridge")]
        kz = -p.L1
        C += [_box(f"{leg}_thigh", -p.arm_r, p.arm_r, -xo, xo, kz + 34.0, p.arm_r, f"{leg}_thigh_upper"),
              _box(f"{leg}_thigh", knee_back(p), p.sv_free, -xo, xo, kz - 16.1, kz + 16.3, f"{leg}_thigh_knee")]
        C += [_box(f"{leg}_calf", -p.arm_r, p.arm_r, -xo, xo, -(p.web_r + p.web_t), p.arm_r, f"{leg}_calf_u"),
              _box(f"{leg}_calf", -p.tip_d / 2, p.tip_d / 2, -p.tip_d / 2, p.tip_d / 2, -(p.L2 - p.foot_r) + 10.0, -(p.web_r + p.web_t), f"{leg}_calf_bar"),
              Collision(f"{leg}_foot", "sphere", (p.foot_r,), (0, 0, 0), f"{leg}_foot_col", friction=0.9)]
    return C


def _robot_sites(p):
    return [Site("imu", "base", (IMU_C[0], IMU_C[1], IMU_C[2] + 2.0)),
            Site("front_camera", "base", (cam_x(p) + 12.0, 0.0, CAM_Z + 12.5), kind="camera", xyaxes=(0, -1, 0, 0, 0, 1), fovy=41.0)] + \
           [Site(f"{leg}_foot_site", f"{leg}_foot", (0, 0, 0)) for leg in LEGS]


def _pose_from_q(q):
    """URDF の関節角 [rad] → 設計の姿勢 (γ, α, β) [度]"""
    pose = {}
    for leg, (sx, sy) in LEGS.items():
        pose[leg] = (sy * math.degrees(q.get(f"{leg}_hip_joint", 0.0)),
                     math.degrees(q.get(f"{leg}_thigh_joint", 0.0)),
                     -math.degrees(q.get(f"{leg}_calf_joint", 0.0)))
    return pose


_a, _b = ik(p, X_STAND, -H_STAND)
HOME_Q = {}
for _leg in LEGS:
    HOME_Q[f"{_leg}_hip_joint"] = 0.0
    HOME_Q[f"{_leg}_thigh_joint"] = math.radians(_a)
    HOME_Q[f"{_leg}_calf_joint"] = -math.radians(_b)

ROBOT_README = """
## 関節の向き（Unitree Go1/Go2・legged_gym・Isaac Lab のひな形と同じ）

- 全関節 0 で脚はまっすぐ下。リンクの座標軸は、全関節 0 のとき台座と同じ向き（x 前・y 左・z 上）
- 設計図の角度との関係: `hip` = 左脚は γ・右脚は −γ（+ で左へ傾く。左脚は外、右脚は内）、`thigh` = α（+ でひざが後ろへ）、`calf` = −β（− でひざが曲がる）
- 股の高さ 70mm 以下まで低くしたときは、hip を ±0.21 rad（±12°）までにしてください（ひざサーボが胴体の横に来るため）。URDF の範囲では表せないので制御側で制限します
- 足先は固定関節 `{…}_foot_fixed` の先の `{…}_foot` リンク（半径 11mm の球。実物は外径 22mm・底の平らな市販ゴムキャップ）。Isaac Gym/Lab で消えないよう `dont_collapse="true"` を付けています
- 台座のリンク名は `base`。接触のペナルティは `thigh` と `calf`、転倒の判定は `base` が目安です
- 立ち姿勢では、足先を股の真下より 17mm 後ろに置いています（ひざが後ろ向きで重心が後ろに寄るため）

## サーボ（STS3215 12V）の値の根拠

- 最大トルク 2.94 N·m = 停動トルク 30 kg·cm @12V。最大速度 4.72 rad/s = 無負荷 0.222 s/60° @12V。減速比 1:345、位置は 4096 / 回転
- kp 10・kv 0.2・armature 0.003（ロータ 約 2.5×10⁻⁸ kg·m² × 345² の推定）・damping 0.1・摩擦 0.1 は、実機で同定するまでの目安です。
  1 関節ずつ脚を浮かせてステップ状の目標を与え、実機とシミュレーションの応答を重ねて合わせてください
- 実際のサーボは速くなるほど出せるトルクが下がります（無負荷速度で 0）。MuJoCo の位置サーボでは再現されません。Isaac Lab なら `DCMotorCfg` で表せます
- 実機との角度の対応: `rad = (位置 − 位置₀) × 2π / 4096 × 向き`。全関節 0（脚をまっすぐ下）の姿勢で各サーボの位置₀を読み、
  関節を + に動かしてサーボの値が増えるか減るかで向き（±1）を決めます

## センサ（MJCF）

- `imu` サイト: 台座の (0.063, 0, −0.006) m。軸は台座と同じ向き。センサ `imu_quat`・`imu_gyro`・`imu_acc`。
  実機の BNO085 の取り付け向きが違う場合はソフト側で回転してください
- `front_camera`: 鼻先のカメラの位置。縦の画角 41°（Camera Module 3 の標準レンズ）。実機のカメラは上下さかさまに付けるので、画像は 180° 回して使います
- `{…}_foot_site`: 足先の球の中心

## 読み込み方

MuJoCo:

```bash
python -m mujoco.viewer --mjcf=scene.xml            # 画面で動かす（ダブルクリックで選び、Ctrl+右ドラッグで力を加えられる）
python sim_check.py --video                          # 立つ・立ち上がる・足踏みの確認 → sim_check.png / sim_check.txt / sim_trot.mp4
```

```python
import mujoco
m = mujoco.MjModel.from_xml_path("scene.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)                 # 立ち姿勢
d.ctrl[:] = d.qpos[7:]                               # アクチュエータは脚ごとに hip, thigh, calf（FL, FR, RL, RR の順）
mujoco.mj_step(m, d)
```

Isaac Lab（2.x の書き方の目安。版によって引数名が違うことがあります）:

```python
import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg

QUADRUPED_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(asset_path="kenzu_quadruped.urdf", fix_base=False, merge_fixed_joints=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0))),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.17),
        joint_pos={".*_hip_joint": 0.0, ".*_thigh_joint": 0.879, ".*_calf_joint": -1.487}),
    actuators={"legs": DCMotorCfg(joint_names_expr=[".*_joint"], saturation_effort=2.94, effort_limit=2.94,
                                  velocity_limit=4.72, stiffness=10.0, damping=0.2, armature=0.003, friction=0.1)},
)
```

legged_gym（Isaac Gym）: `asset.file` にこの URDF、`foot_name = "foot"`、`penalize_contacts_on = ["thigh", "calf"]`、
`terminate_after_contacts_on = ["base"]`、`default_joint_angles` に上の立ち姿勢、`stiffness = {"joint": 10.}`、`damping = {"joint": 0.2}`。

## 簡略化していること

- 衝突形状は箱と球の近似です（胴体の下の角の面取りや細かい凹凸は省略）
- 電子部品の外形は箱で近似しています
- ねじ・配線の質量（脚 1 本あたり約 19 g、胴体 107 g）と、サーボの kp・kv・armature・摩擦は推定値です。
  組み立てたら実機の重さを量り、`project.py` の値を直して作り直してください
"""

project.robot = RobotSpec(
    name="kenzu_quadruped", base="base", joints=_robot_joints(p), link_of=_link_of,
    zero_pose={leg: (0.0, 0.0, 0.0) for leg in LEGS}, collisions=_robot_collisions,
    pose_from_q=_pose_from_q, home_q=HOME_Q, sites=_robot_sites, imu_site="imu",
    foot_links=[f"{leg}_foot" for leg in LEGS], readme_extra=ROBOT_README,
    extra_files=[str(Path(__file__).resolve().parent / "tools" / "sim_check.py")])
