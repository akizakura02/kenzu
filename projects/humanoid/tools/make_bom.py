"""購入リスト（xlsx）を作る。先に kenzu build で out/report.json を作っておく。
  python projects/humanoid/tools/make_bom.py        # kenzu のフォルダで
価格は 2026/12/17 に調べたもの。調べきれなかったものは「目安（未確認）」と書いてある。
"""
import json
import math
import re
import sys
from pathlib import Path
from urllib.parse import quote

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE.parents[1]))
from kenzu.build import load_project                                   # noqa: E402

prj = load_project(HERE / "project.py")
sys.path.insert(0, str(HERE))
from hum.screws import SETS                                           # noqa: E402

rep = json.loads((HERE / "out" / "report.json").read_text(encoding="utf-8"))

FONT, BLUE = "Arial", "0000FF"
F = lambda **k: Font(name=FONT, **k)
thin = Side(style="thin", color="BBBBBB")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
HEAD, TOTAL, KEY = (PatternFill("solid", fgColor=c) for c in ("DDE6F0", "F2F2F2", "FFF2CC"))
CHK, OLD, EST = "確認済み（2026/12/17）", "確認済み（2026/12/3）", "目安（未確認）"
sw = lambda q: "https://www.switch-science.com/search?q=" + quote(q)
az = lambda q: "https://www.amazon.co.jp/s?k=" + quote(q)
ms = lambda q: "https://jp.misumi-ec.com/vona2/result/?Keyword=" + quote(q)
mt = lambda q: "https://www.monotaro.com/s/?c=&q=" + quote(q)

paht = sum(p["mass_g"] * p["qty"] for p in rep["parts"].values() if p.get("material") == "PAHT-CF")
asa = sum(p["mass_g"] * p["qty"] for p in rep["parts"].values() if p.get("material") == "ASA")
n_paht, n_asa = math.ceil(paht * 1.12 / 500), math.ceil(asa * 1.15 / 1000)

# 区分, カテゴリ, 品名, 仕様・用途, 必要数, 購入単位, 購入数, 単価, 購入先, リンク, 価格の状態, 備考
items = [
    ("必須", "モーター", "RobStride 04（ピーク 120 N·m）", "股ピッチ・股ロール・ひざ（左右）", 6, "1 個", 6, 54497, "スイッチサイエンス", sw("RobStride 04"), CHK, "CAN、48V。付属ケーブルつき。調べた時点の一覧ページでは売り切れの表示"),
    ("必須", "モーター", "RobStride 03（ピーク 60 N·m）", "股ヨー・足首ピッチ（左右）・腰ヨー", 5, "1 個", 5, 48085, "スイッチサイエンス", sw("RobStride 03"), CHK, "調べた時点の一覧ページでは売り切れの表示"),
    ("必須", "モーター", "RobStride 06（ピーク 36 N·m）", "肩ピッチ・肩ロール（左右）", 4, "1 個", 4, 44880, "スイッチサイエンス", sw("RobStride 06"), CHK, "調べた時点の在庫は 3 個"),
    ("必須", "モーター", "RobStride 02（ピーク 17 N·m）", "足首ロール・肩ヨー・ひじ（左右）", 6, "1 個", 6, 30988, "スイッチサイエンス", sw("RobStride 02"), CHK, "調べた時点では売り切れ。海外の代理店（Seeed Studio など）も候補"),
    ("必須", "モーター", "RobStride 05（ピーク 5.5 N·m）", "手首（左右）", 2, "1 個", 2, 23508, "スイッチサイエンス", sw("RobStride 05"), CHK, ""),
    ("必須", "モーター", "FEETECH STS3215 12V 版（2 個セット）", "首ヨー・首ピッチ・グリッパ（左右）", 4, "2 個", 2, 6979, "Amazon（DIYmall）", "https://www.amazon.co.jp/dp/B0FVS5HD2V", OLD, "4 脚ロボットと同じもの。必ず 12V 版"),
    ("必須", "モーター", "Waveshare バスサーボドライバ（2 個入り）", "STS3215 ×4 を USB で動かす（1 枚使用）", 1, "2 個", 1, 4441, "Amazon", "https://www.amazon.co.jp/dp/B0DK79JNNK", OLD, "4 脚ロボットの予備があれば不要"),
    ("必須", "電源", "LiPo 6S 22.2V 8000mAh（170×61×58mm まで）", "2 本直列で 12S 44.4V", 2, "1 本", 2, 15999, "Amazon（Yowoo）", az("6S 8000mAh リポバッテリー"), CHK, "電池室の内寸は 1 本あたり 63×63×高さ 178mm。必ず同じ型・同じ時期のものを 2 本"),
    ("必須", "電源", "RobStride 電源基板（4 系統・回生の放電・非常停止）", "48V の分配、無線の非常停止", 1, "1 枚", 1, 23000, "RobStride の代理店", "https://www.google.com/search?q=" + quote("RobStride power distribution board 4 channel"), EST, "海外価格 €108.90 / $150 を円にした目安"),
    ("必須", "電源", "回生の放電抵抗 5Ω 100W（アルミケース）", "電源基板の放電端子へ", 1, "1 個", 1, 1200, "Amazon", az("メタルクラッド抵抗 5Ω 100W"), EST, "基板の指定は 3〜10Ω・50W 以上"),
    ("必須", "電源", "DC-DC 48V→12V 20A（74×74×32mm）", "Jetson と STS3215 の電源", 1, "1 個", 1, 3580, "Amazon", az("DC-DC コンバーター 48V 12V 20A 240W 防水"), CHK, "入力 60V 以上に対応するものを選ぶ（満充電 50.4V）"),
    ("必須", "電源", "非常停止ボタン Φ16（b 接点）", "背中の外装に取付", 1, "1 個", 1, 1500, "モノタロウ", mt("非常停止 押ボタン 16mm"), EST, "電源基板の非常停止端子へ"),
    ("必須", "電源", "XT90-S（アンチスパーク）・直列ケーブル・80A ヒューズ", "主電源の抜き差しと保護", 1, "1 式", 1, 5000, "Amazon", az("XT90-S アンチスパーク コネクタ"), EST, "主スイッチの代わりに XT90-S の抜き差しで入切"),
    ("必須", "電源", "シリコン電線 12AWG・14AWG・16AWG、CAN 用ツイスト線", "配線一式（シート「配線」）", 1, "1 式", 1, 9000, "Amazon", az("シリコンワイヤー 14AWG 赤 黒"), EST, ""),
    ("必須", "電源", "XT30(2+2) コネクタ・GH1.25-2P・XT30 プラグ", "モーター間の数珠つなぎ", 1, "1 式", 1, 8000, "Amazon / 代理店", az("XT30 2+2 コネクタ"), EST, "RS04/03 は XT30＋GH1.25、RS06/02/05 は XT30(2+2)。モーターに付属する線も使う"),
    ("必須", "制御", "Jetson Orin Nano Super 開発者キット", "制御用の PC（歩行の方策・カメラの処理）", 1, "1 台", 1, 51040, "ELSA / RS", "https://www.google.com/search?q=" + quote("Jetson Orin Nano Super 開発者キット ELSA"), CHK, "RS は ¥50,875"),
    ("必須", "制御", "RobStride USB-CAN ハブ（5 系統）", "左脚・右脚・左腕・右腕・腰の 5 系統（1Mbps）", 1, "1 枚", 1, 11500, "RobStride の代理店", "https://www.google.com/search?q=" + quote("RobStride USB CAN 5 channel"), EST, "海外価格 $75 を円にした目安"),
    ("必須", "制御", "BNO085 9 軸 IMU ボード", "胴体の床に取付（I2C）", 1, "1 個", 1, 3799, "Amazon（Rakstore）", "https://www.amazon.co.jp/dp/B0999PYZ24", OLD, ""),
    ("必須", "制御", "RealSense D435i", "頭の深度カメラ", 1, "1 台", 1, 84799, "国内の代理店", az("RealSense D435i"), CHK, "外形 90×25×25mm の D435 / D435i なら同じ取付"),
    ("必須", "機構", "深溝玉軸受 6812ZZ（60×78×10）", "股ヨー 2・腰ヨー 1", 3, "1 個", 3, 2000, "Amazon / モノタロウ", mt("6812ZZ"), EST, "国産品は 1 桁高いことがある。この荷重では汎用品でよい"),
    ("必須", "機構", "深溝玉軸受 6806ZZ（30×42×7）", "股ロール 2・ひざ 2・首 1", 5, "1 個", 5, 650, "ミスミ（B6806ZZ）", ms("B6806ZZ"), CHK, ""),
    ("必須", "機構", "深溝玉軸受 6804ZZ（20×32×7）", "肩ロール 2・ひじ 2・足首ロール 2", 6, "1 個", 6, 600, "ミスミ", ms("B6804ZZ"), EST, ""),
    ("必須", "機構", "深溝玉軸受 6001ZZ（12×28×8）", "足首ピッチ 4", 4, "1 個", 4, 300, "ミスミ", ms("B6001ZZ"), EST, ""),
    ("必須", "機構", "ロッドエンド めねじ M8（PHS8、静定格 5kN 以上）", "足首のロッドの両端", 4, "1 個", 4, 1500, "ミスミ / モノタロウ", ms("PHS8"), EST, "幅 12・外径 24・長さ（中心〜端）36mm"),
    ("必須", "機構", "M8 寸切りボルト 150mm・M8×35 / ×30 ボルト・ナット・座金", "ロッドの軸と、目を止めるボルト", 1, "1 式", 1, 1200, "モノタロウ", mt("寸切りボルト M8"), EST, "ロッドは目の中心どうし 188mm に合わせる"),
    ("必須", "機構", "ショルダーボルト Φ12×60（ねじ M10）・M10 ナット", "足首ピッチの軸", 2, "1 個", 2, 900, "ミスミ", ms("ショルダーボルト 12 60 M10"), EST, "h8 以下のはめ合い"),
    ("必須", "機構", "アルミフレーム 2020（溝幅 6）× 360mm、両端 M5 タップ", "胴体の背骨", 4, "1 本", 4, 900, "ミスミ（HFS5-2020-360-TPW）", ms("HFS5-2020-360-TPW"), EST, ""),
    ("必須", "機構", "M5 T ナット（溝幅 6 用、後入れ）", "肩の台 8・電池室 4・棚 2・パネル 4・外装 12", 30, "50 個", 1, 1500, "Amazon", az("2020 アルミフレーム Tナット M5 50個"), EST, ""),
    ("必須", "機構", "ねじ・ナット・座金・平行ピン 一式", "シート「ねじ・締結」（強度区分 10.9 以上）", 1, "1 式", 1, 15000, "ミスミ / モノタロウ", mt("六角穴付ボルト M4"), EST, "モーターの出力側は必ずねじゆるみ止め剤"),
    ("必須", "機構", "天然ゴムシート 5mm（靴底）・2mm（爪）", "靴底 222×96 が 2 枚、爪 28×46 が 4 枚", 1, "1 式", 1, 2500, "モノタロウ", mt("天然ゴムシート 5mm"), EST, "硬さ 60〜65 度。ゴム系接着剤で貼る"),
    ("必須", "印刷材料", "PAHT-CF フィラメント 0.5kg（Bambu Lab）", f"構造部品 {paht / 1000:.1f} kg ＋ 予備 12%", n_paht, "0.5 kg", n_paht, 12580, "Bambu Lab 公式", "https://jp.store.bambulab.com/en/products/paht-cf", CHK, "箱つきのプリンタと硬化ノズルが必要。同じ PA12 系のカーボン入りナイロンなら他社品でも可（強さの検査はこの材料のデータで計算）"),
    ("必須", "印刷材料", "ASA フィラメント 1kg", f"外装・頭 {asa / 1000:.1f} kg ＋ 予備", n_asa, "1 kg", n_asa, 4500, "Bambu Lab 公式", "https://jp.store.bambulab.com/", EST, "PETG でも可"),
    ("推奨", "充電・安全", "2 チャンネル充電器（6S 400W、AC 入力）", "2 本を別々にバランス充電", 1, "1 台", 1, 25000, "Amazon", az("HOTA D6 Pro 充電器"), EST, "直列のままの 12S で充電しない"),
    ("推奨", "充電・安全", "LiPo セーフバッグ・セルチェッカー", "充電・保管", 1, "1 式", 1, 2500, "Amazon", az("リポバッテリー セーフティバッグ 大"), EST, ""),
    ("推奨", "充電・安全", "門型の吊り具（100kg 以上）＋ スリング", "調整中の転倒防止（下のアイナット 4 個から吊る。頭の上に幅 200 mm 以上の枠を入れる）", 1, "1 式", 1, 25000, "Amazon / モノタロウ", mt("門型クレーン 簡易"), EST, "36 kg あるので、立たせる試験は必ず吊った状態で始める"),
    ("推奨", "充電・安全", "アイナット M5 ×4・M5×30 寸切り ×4・大きい座金", "首の台の四隅の M5 ボルトと替えて、アルミフレームから直接吊る", 1, "1 式", 1, 1500, "モノタロウ", mt("アイナット M5"), EST, "1 個 30 kg 以上に耐えるもの"),
    ("推奨", "制御", "NVMe SSD 500GB・USB-C の L 形ケーブル・無線コントローラ", "Jetson の保存先・カメラの配線・遠隔操作", 1, "1 式", 1, 13000, "Amazon", az("NVMe SSD 500GB M.2 2280"), EST, ""),
    ("推奨", "工具", "トルクドライバ / レンチ（1〜6 N·m）・ねじゆるみ止め剤・リーマ Φ4 / Φ12", "締め付けとはめ合いの仕上げ", 1, "1 式", 1, 15000, "Amazon", az("トルクレンチ 小型 1-6N・m"), EST, ""),
]

wb = Workbook()


def sheet(ws, title, notes, hdr, widths, H=5):
    ws["A1"] = title
    ws["A1"].font = F(bold=True, size=14)
    for i, t in enumerate(notes):
        ws.cell(2 + i, 1, t).font = F(size=10, color="555555")
    for j, (h, w) in enumerate(zip(hdr, widths), 1):
        c = ws.cell(H, j, h)
        c.font, c.fill, c.border = F(bold=True, size=10), HEAD, BOX
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = ws.cell(H + 1, 1)
    return H + 1


def put(ws, r, vals, center=()):
    for j, v in enumerate(vals, 1):
        c = ws.cell(r, j, v)
        c.font, c.border = F(size=10), BOX
        c.alignment = Alignment(vertical="top", wrap_text=True, horizontal="center" if j in center else None)


# ------------------------------------------------------------ 購入リスト
ws = wb.active
ws.title = "購入リスト"
r = sheet(ws, "1.6m ヒューマノイド 購入リスト",
          ["価格は税込の目安で、変動します。「確認済み」は販売ページで見た価格、「目安（未確認）」は価格を確かめられなかったものです。送料・関税は含みません。",
           "青い文字（購入数・単価）は書き換えられます。小計と合計は式で計算し直されます。プリンタ・はんだごてなどの工具は含めていません。"],
          ["No", "区分", "カテゴリ", "品名", "仕様・用途", "必要数", "購入単位", "購入数", "単価（円）", "小計（円）", "購入先", "リンク", "価格の状態", "備考"],
          [5, 7, 11, 40, 36, 8, 9, 8, 12, 13, 20, 8, 15, 48])
first, row_of = r, {}
for n, (kind, cat, name, use, need, unit, buy, price, shop, link, chk, note) in enumerate(items, 1):
    put(ws, r, [n, kind, cat, name, use, need, unit, buy, price, f"=H{r}*I{r}", shop, "開く", chk, note], center=(1, 2, 6, 7, 8, 12))
    for j in (8, 9):
        ws.cell(r, j).font = F(size=10, color=BLUE)
    for j in (9, 10):
        ws.cell(r, j).number_format = '"¥"#,##0'
    ws.cell(r, 12).hyperlink = link
    ws.cell(r, 12).font = F(size=10, color="0563C1", underline="single")
    if chk == EST:
        ws.cell(r, 13).font = F(size=10, color="B45F06")
    row_of[name] = r
    r += 1
last = r - 1
r += 1
rng = lambda c: f"${c}${first}:${c}${last}"
tot = {}
for label, f in [("モーター（必須の内数）", f'=SUMIFS({rng("J")},{rng("B")},"必須",{rng("C")},"モーター")'), ("必須 の合計", f'=SUMIFS({rng("J")},{rng("B")},"必須")'), ("推奨 の合計", f'=SUMIFS({rng("J")},{rng("B")},"推奨")'),
                 ("必須＋推奨", None), ("うち価格が未確認の分", f'=SUMIFS({rng("J")},{rng("M")},"{EST}")')]:
    tot[label] = r
    f = f or f"=J{tot['必須 の合計']}+J{tot['推奨 の合計']}"
    for j in range(1, 15):
        ws.cell(r, j).fill, ws.cell(r, j).border = (KEY if label == "必須＋推奨" else TOTAL), BOX
    ws.cell(r, 4, label).font = F(bold=True, size=10)
    c = ws.cell(r, 10, f)
    c.number_format, c.font = '"¥"#,##0', F(bold=True, size=10)
    r += 1
ws.auto_filter.ref = f"A{first - 1}:N{last}"

# ------------------------------------------------------------ 印刷部品
w2 = wb.create_sheet("印刷部品")
SOLID = [n for n, d in prj.parts.items() if d.kind == "printed" and d.infill and d.infill > 0.99]
r = sheet(w2, "印刷部品（STL は out/stl/。印刷の向きに回してあります。すべてサポートなし）",
          ["_R は左右反転の部品です。層 0.2mm、壁の厚み 2mm（0.4mm ノズルなら 5 周）、充填率は表のとおり。質量は壁＋中身の計算値です。", "最初に fit_gauge.stl（試し刷り、37 g。下の表と合計には入れていません）を 1 個印刷して、軸受とピンのはめ合いを確かめてください。PAHT-CF は印刷前に 80℃ で 8 時間以上乾燥し、印刷後も 80〜100℃ でアニールすると層の強さが安定します。"],
          ["No", "STL ファイル", "説明", "個数", "材料", "充填率", "1 個 g", "合計 g", "印刷の外形 mm", "ブリッジ", "備考"], [5, 24, 50, 7, 11, 9, 9, 10, 20, 9, 34])
first2 = r
n = 0
for nm, q in rep["parts"].items():
    if q["kind"] != "printed" or not q["qty"]:
        continue
    n += 1
    d = prj.parts[nm]
    fp = q["print"]["footprint_mm"] + [q["print"]["height_mm"]]
    put(w2, r, [n, nm + ".stl", q["desc"], q["qty"], q["material"], d.infill, q["mass_g"], f"=D{r}*G{r}", " × ".join(f"{v:.0f}" for v in fp), q["print"]["overhang"]["bridges"],
                "・".join([t for t, c in (("充填率 100%（中まで詰める）", nm in SOLID), ("左右反転", bool(d.mirror_of))) if c])], center=(1, 4, 5, 6, 9, 10))
    w2.cell(r, 6).number_format = "0%"
    for j in (7, 8):
        w2.cell(r, j).number_format = "#,##0"
    r += 1
put(w2, r, ["", "合計", "", f"=SUM(D{first2}:D{r - 1})", "", "", "", f"=SUM(H{first2}:H{r - 1})", "", "", ""], center=(4,))
for j in range(1, 12):
    w2.cell(r, j).fill, w2.cell(r, j).font = TOTAL, F(bold=True, size=10)
w2.cell(r, 8).number_format = "#,##0"

# ------------------------------------------------------------ ねじ・締結
w3 = wb.create_sheet("ねじ・締結")
EXTRA = [("六角穴付ボタンボルト M5×8", 12, "外装 8（前の下 4・前の上 2・後ろの上 2）・電池室 4"), ("つまみねじ M5×10", 4, "背中の下の外装 = 電池のふた"), ("六角穴付ボルト M5×10", 6, "棚 2・電装パネル 4"),
         ("タッピングねじ M3×10", 8, "外装の上のふち 4・頭の外装 4"), ("タッピングねじ M3×8", 8, "電源基板 4・CAN ハブ 4"), ("六角穴付ボルト M4×12 ＋ ナット", 4, "DC-DC"), ("M3×16 ＋ ナット・スペーサ 8mm", 4, "Jetson（長穴で位置を合わせる）"),
         ("タッピングねじ M2.5×6", 8, "IMU 4・サーボドライバ 4"), ("六角穴付ボタンボルト M3×6", 26, "STS3215 のホーン 24（首ピッチ 8・爪 16）・カメラ 2"), ("六角穴付ボルト M3×8", 4, "首ヨーのホーン"), ("タッピングねじ M2×8", 16, "STS3215 のケース（4 個 × 4 本）"),
         ("T ナット M5（溝幅 6）", 22, "電池室 4・棚 2・パネル 4・外装 12（肩の台の 8 個は上の行に含む）"), ("六角ボルト M8×35 ＋ ナット", 2, "クランク側（ボルトの頭はクランクの裏の六角の穴）"), ("六角ボルト M8×30 ＋ ナット", 2, "足首のレバー側"), ("平座金 M8", 12, "ロッドの目の内側に 2 枚・外側に 1 枚ずつ")]
r = sheet(w3, "ねじ・ピンの使い道と本数（熱圧入インサートは使いません）",
          ["上の段は、設計の中に実物の長さのねじを置いて、穴の位置・頭の座・先端の当たりを全姿勢で検査してあるものです。", "モーターのねじ穴は深さが決まっています（RS04 出力 6.5 / RS03 6 / RS06 6 / RS02 7 / RS05 3.5mm）。表より長いねじは使わないでください。"],
          ["規格", "本数（1 台）", "使う場所", "検査"], [34, 13, 88, 12])
tab = {}
for nm, (q, spec) in SETS.items():
    for s, k in spec:
        tab.setdefault(s, [0, []])
        tab[s][0] += q * k
        tab[s][1].append(f"{prj.parts[nm].desc}（{k} 本 × {q}）")
key = lambda s: (0 if "ボルト" in s or "皿" in s else 1 if "ピン" in s else 2, re.sub(r"M(\d+)×(\d+)", lambda m: f"M{int(m[1]):02d}×{int(m[2]):03d}", s))
first3 = r
for s in sorted(tab, key=key):
    put(w3, r, [s, tab[s][0], " / ".join(tab[s][1]), "済み"], center=(2, 4))
    r += 1
for s, k, u in EXTRA:
    put(w3, r, [s, k, u, "—"], center=(2, 4))
    r += 1
put(w3, r, ["合計（本・個）", f"=SUM(B{first3}:B{r - 1})", "", ""], center=(2,))
for j in range(1, 5):
    w3.cell(r, j).fill, w3.cell(r, j).font = TOTAL, F(bold=True, size=10)
r += 2
for t in ("締め付けの目安（樹脂の座が負けない範囲）: M3 = 0.8 N·m、M4 = 1.5 N·m、M5 = 3.0 N·m、M6（骨盤の通しボルト） = 5 N·m。出力フランジのねじは、ねじゆるみ止め剤（中強度）を付けて 2 回に分けて対角に締める。",
          "最初の 10 時間動かしたら、全部のねじを締め直す（樹脂がなじんで軸力が落ちるため）。"):
    w3.cell(r, 1, t).font = F(size=10)
    r += 1

# ------------------------------------------------------------ 配線
w4 = wb.create_sheet("配線")
r = sheet(w4, "電源と通信の配線", ["モーターは 5 系統の CAN（1Mbps）に分け、電源基板の 4 系統（各 20A 定格）から数珠つなぎにします。長さは関節の端まで動かしても引っ張られない余裕を含む目安です。", "ID は、系統ごとに付け根から 1, 2, 3 … と振ると分かりやすくなります。"],
          ["区間", "線", "長さの目安 mm", "通り道・注意"], [40, 34, 15, 92])
for row in [("電池 A（＋）→ 電池 B（−）を直列 → XT90-S → 80A ヒューズ → 電源基板", "12AWG", 350, "電池室の前の壁の上の切り欠きを通す。XT90-S を抜くと全部の電源が切れる"),
            ("電源基板 1 → 左脚（股ピッチ → 股ロール → 股ヨー → ひざ → 足首ピッチ → 足首ロール）", "14AWG ×2 ＋ ツイスト線（CAN）", 1900, "胴体の床の左右の長穴 → 腰の外を回す（腰ヨー ±90° の余裕 250mm）→ 骨盤の窓。RS04 の付属ケーブルは後ろで曲げ、中空の軸受ピン（Φ21）から出す"),
            ("電源基板 2 → 右脚（同じ）", "14AWG ×2 ＋ ツイスト線（CAN）", 1900, "同上"),
            ("電源基板 3 → 左腕（肩ピッチ → 肩ロール → 肩ヨー → ひじ → 手首）", "16AWG ×2 ＋ ツイスト線（CAN）", 1100, "わきの V 形の切り欠き → 肩の台の下 → 上腕の窓 → ひじ → 前腕の窓"),
            ("電源基板 4 → 右腕（同じ）", "16AWG ×2 ＋ ツイスト線（CAN）", 1100, "同上"),
            ("電源基板 4 → 腰ヨー", "16AWG ×2 ＋ ツイスト線（CAN 5 番目の系統）", 400, "腰のハウジングの切り欠き"),
            ("電源基板 → DC-DC（48V→12V）→ Jetson・サーボドライバ", "16AWG", 500, "電装パネルの穴を通す。Jetson は DC ジャック（9〜20V）"),
            ("CAN ハブ → Jetson", "USB-C", 250, "電装パネルの下 → 棚の Jetson"),
            ("サーボドライバ → 首ヨー → 首ピッチ", "STS3215 の 3 ピン", 400, "首の台の前の穴"),
            ("サーボドライバ → 左右のグリッパ", "3 ピンの延長 22AWG", 1100, "腕の配線と一緒に通す"),
            ("カメラ → Jetson", "USB-C（L 形）→ USB-A 3.0", 700, "頭のフレームの穴 → 首の後ろ。首ヨー ±90° の余裕 100mm"),
            ("IMU → Jetson", "I2C 4 芯", 400, "短く。モーターの線から離す"),
            ("非常停止ボタン → 電源基板", "22AWG ×2", 350, "無線の非常停止（電源基板に付属）と両方使う"),
            ("各 CAN 系統の端", "終端抵抗 120Ω", None, "系統のいちばん先のモーターに 1 個。ハブ側は内蔵の抵抗を有効にする（ハブの説明書で確認）")]:
    put(w4, r, list(row), center=(3,))
    r += 1

# ------------------------------------------------------------ メモ
w5 = wb.create_sheet("メモ")
w5["A1"] = "メモ"
w5["A1"].font = F(bold=True, size=14)
m = rep["mass"]
MEMO = [("総質量（設計計算）", f"約 {m['total_g'] / 1000:.1f} kg（電池・ねじ・配線の見積もりを含む）"),
        ("モーターの価格", "スイッチサイエンスの単品価格の合計です。12 月 17 日の一覧ページでは RobStride 04・03・02 が売り切れの表示だったので、発注の前に入荷の予定を問い合わせてください。台数がまとまる場合は、代理店に見積もりを頼むと下がることがあります。"),
        ("モーターの代わり", "外形と取付穴は RobStride の公式 STEP（2026 年 10・11 月版）に合わせてあります。別の製品に替えるときは hum/hw.py の寸法を直し、ビルドと検査をやり直してください。"),
        ("PAHT-CF", "構造部品の強さの検査は Bambu Lab の PAHT-CF のデータ（層間の曲げ強さ 吸湿時 49 MPa）で計算しています。PLA・PETG では強さも熱も足りません。"),
        ("金属への置き換え", "長く使う場合や転倒が多い場合は、股ブラケット・脚の U・足首ブロックを、out/step/ の STEP からアルミの切削で頼むのが次の一手です（形は左右の壁や穴をそのまま加工できる範囲）。"),
        ("電池の安全", "LiPo は航空便で送れないことがあります。充電は必ず 2 本に分けて 6S で、人のいる所で行ってください。満充電のまま保管しない（1 セル 3.8V 前後で保管）。"),
        ("価格を調べた日", "2026 年 12 月 17 日（STS3215・ドライバ・IMU は 12 月 3 日）")]
for i, (a, b) in enumerate(MEMO, 3):
    for j, v in enumerate((a, b), 1):
        c = w5.cell(i, j, v)
        c.font, c.border = F(size=10, bold=j == 1), BOX
        c.alignment = Alignment(vertical="top", wrap_text=True)
w5.column_dimensions["A"].width, w5.column_dimensions["B"].width = 24, 110

# ------------------------------------------------------------ 片脚の試作
w6 = wb.create_sheet("片脚の試作")
LEG = {"pelvis_half": 1, "hip_bracket": 1, "yoke_leg": 2, "pivot_leg": 2, "yaw_collar": 1, "thigh_upper": 1, "thigh_lower": 1, "shank_upper": 1, "shank_lower": 1, "ankle_crank": 1, "ankle_block": 1, "foot": 1, "pivot_small": 1, "fit_gauge": 1}
leg_g = sum(rep["parts"][k]["mass_g"] * q for k, q in LEG.items())
n_leg = math.ceil(leg_g * 1.15 / 500)
find = lambda t: next(n for n in row_of if n.startswith(t))
leg_items = [("RobStride 04", 3, "股ピッチ・股ロール・ひざ"), ("RobStride 03", 2, "股ヨー・足首ピッチ"), ("RobStride 02", 1, "足首ロール"), ("LiPo 6S", 2, "本番と同じ 2 本直列"), ("RobStride 電源基板", 1, "本番でそのまま使う"), ("回生の放電抵抗", 1, ""), ("非常停止ボタン", 1, ""),
             ("XT90-S", 1, ""), ("シリコン電線", 1, ""), ("XT30(2+2)", 1, ""), ("RobStride USB-CAN", 1, "はじめはパソコンにつなぐ（Jetson はまだ要らない）"), ("深溝玉軸受 6812ZZ", 1, "股ヨー"), ("深溝玉軸受 6806ZZ", 2, "股ロール・ひざ"), ("深溝玉軸受 6804ZZ", 1, "足首ロール"),
             ("深溝玉軸受 6001ZZ", 2, "足首ピッチ"), ("ロッドエンド", 2, "足首のロッド"), ("M8 寸切りボルト", 1, ""), ("ショルダーボルト", 1, "足首ピッチの軸"), ("ねじ・ナット", 1, "全体の分をまとめて"), ("天然ゴムシート", 1, ""), ("PAHT-CF", n_leg, f"片脚と骨盤の半分 {leg_g / 1000:.1f} kg ＋ 予備")]
r = sheet(w6, "片脚だけ先に作る場合の買い物",
          ["左脚 1 本と骨盤の半分を作業台に固定して動かし、はめ合い・発熱・がた・配線を確かめてから残りを買う進め方です。単価は「購入リスト」のシートから引いているので、そちらを直せばここも変わります。",
           "ここで買ったものは、すべて本番でそのまま使えます。印刷する部品: " + "、".join(f"{k}" + (f" ×{q}" if q > 1 else "") for k, q in LEG.items())],
          ["No", "品名", "使うところ", "購入数", "単価（円）", "小計（円）"], [5, 58, 52, 9, 13, 14])
f6 = r
for n, (k, q, u) in enumerate(leg_items, 1):
    nm = find(k)
    put(w6, r, [n, nm, u, q, f"='購入リスト'!I{row_of[nm]}", f"=D{r}*E{r}"], center=(1, 4))
    w6.cell(r, 4).font = F(size=10, color=BLUE)
    w6.cell(r, 5).font = F(size=10, color="008000")
    for j in (5, 6):
        w6.cell(r, j).number_format = '"¥"#,##0'
    r += 1
put(w6, r, ["", "合計", "", "", "", f"=SUM(F{f6}:F{r - 1})"])
for j in range(1, 7):
    w6.cell(r, j).fill, w6.cell(r, j).font = KEY, F(bold=True, size=10)
w6.cell(r, 6).number_format = '"¥"#,##0'

for s in wb:
    s.sheet_view.zoomScale = 90
    s.page_setup.orientation, s.page_setup.fitToWidth, s.page_setup.fitToHeight = "landscape", 1, 0
    s.sheet_properties.pageSetUpPr.fitToPage = True
out = HERE / "humanoid_BOM.xlsx"
wb.save(out)
print(out, f"PAHT-CF {n_paht} 巻 / ASA {n_asa} 巻")
