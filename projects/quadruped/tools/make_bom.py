"""購入リスト（xlsx）を作る。価格は 2026/12/3 の検索結果。
  python projects/quadruped/tools/make_bom.py   （先に kenzu build で out/report.json を作っておく）
"""
import json
from pathlib import Path
from urllib.parse import quote
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.comments import Comment

FONT = "Arial"
BLUE = "0000FF"
F = lambda **k: Font(name=FONT, **k)
thin = Side(style="thin", color="BBBBBB")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
HEAD_FILL = PatternFill("solid", fgColor="DDE6F0")
TOTAL_FILL = PatternFill("solid", fgColor="F2F2F2")
KEY_FILL = PatternFill("solid", fgColor="FFF2CC")

def dp(asin):
    return f"https://www.amazon.co.jp/dp/{asin}"

def srch(q):
    return "https://www.amazon.co.jp/s?k=" + quote(q)

CHK = "検索時に確認"     # 2026/12/3 の検索結果で価格を確認
EST = "目安（未確認）"

# 区分, カテゴリ, 品名, 仕様・用途, 必要数, 購入単位, 購入数, 単価, 購入先, リンク, 価格, 備考
items = [
 ("必須", "サーボ・駆動", "FEETECH STS3215 12V 版（2 個セット）", "全 12 関節（外転・股・ひざ × 4 脚）", 12, "2 個", 6, 6979, "Amazon（DIYmall）", dp("B0FVS5HD2V"), CHK, "必ず 12V 版を選ぶ。1 個売り ¥3,699（B0FGNTDV3Y）もあり。6 個セットの方が安い場合は下の代替案を参照"),
 ("必須", "サーボ・駆動", "Waveshare バスサーボドライバ（2 個入り）", "6 サーボずつ 2 系統（左右の側壁に縦置き）", 2, "2 個", 1, 4441, "Amazon", dp("B0DK79JNNK"), CHK, "42×33mm、取付穴 37×28。電源はねじ端子へ"),
 ("必須", "電源", "Zeee 3S 2200mAh 120C XT60（2 本入り）", "主電源 11.1V。105×34.5×26mm、185g", 1, "2 本", 1, 5799, "Amazon", dp("B0CYGYMT4J"), CHK, "1 本を予備に。底のふたから出し入れ"),
 ("必須", "電源", "ISDT PD60 LiPo 充電器", "3S のバランス充電", 1, "1 台", 1, 1999, "Amazon", dp("B0B49R72J3"), CHK, "入力は USB-PD（65W 以上推奨）。手持ちの LiPo 充電器があれば不要"),
 ("必須", "電源", "降圧コンバータ 12V→5V 5A USB-C 出力（2 個入り）", "ラズパイ 4 の電源", 1, "2 個", 1, 2500, "Amazon（Klnuoxj）", dp("B0FVG5VW36"), CHK, "50×28×15mm 以下を想定。右の側壁に両面テープ。1 個は予備"),
 ("必須", "電源", "XT60 分岐ケーブル", "電池 → ドライバ 2 枚＋降圧コンバータ", 1, "1 本", 1, 970, "Amazon", dp("B0FQB9GYLR"), CHK, ""),
 ("必須", "電源", "電源トグルスイッチ（XT60 付き、12AWG）", "主電源の入切。左の側壁の Φ12.5 穴に取付", 1, "1 個", 1, 1250, "Amazon", dp("B0C1SNFWVX"), CHK, "種類で XT60 を選ぶ。ねじ径 12mm"),
 ("必須", "電源", "XT60 コネクタ オス／メス（5 ペア）", "ドライバ・降圧コンバータ側の配線", 3, "5 ペア", 1, 599, "Amazon", dp("B01GM9IY4Q"), CHK, "はんだ付け"),
 ("必須", "電源", "シリコンワイヤー 16AWG 赤黒", "電源の配線", 1, "1 セット", 1, 1000, "Amazon（検索）", srch("シリコンワイヤー 16AWG 赤 黒"), EST, ""),
 ("必須", "センサ・PC", "Raspberry Pi Camera Module 3（SC0872）", "前方カメラ（鼻先。コネクタを上にして取付）", 1, "1 個", 1, 5960, "Amazon", dp("B0CJN53SDD"), CHK, "付属ケーブル 200mm で配線できる想定"),
 ("必須", "センサ・PC", "BNO085 9 軸 IMU ボード", "姿勢推定（胴体の前、床の柱に固定）", 1, "1 個", 1, 3799, "Amazon（Rakstore）", dp("B0999PYZ24"), CHK, "I2C でラズパイへ"),
 ("必須", "センサ・PC", "USB-A ⇔ USB-C ケーブル 短め（2 本）", "ドライバ 2 枚 ⇔ ラズパイ", 2, "2 本", 1, 1000, "Amazon（検索）", srch("USB-C ケーブル 短い 20cm 2本"), EST, "20〜30cm"),
 ("必須", "足先", "椅子脚ゴムキャップ 内径 16mm（ゴム製・丸型）", "足先。すね先の丸棒 Φ16.2 に差し込むだけ", 4, "8 個", 1, 1451, "Amazon（uxcell）", srch("uxcell 椅子足パッド テーブル足キャップ ゴム ラウンド 内径16mm"), EST, "外径 22×高さ 28.5mm 前後のもの。底の厚みを測って project.py の cap_bottom を直してからすねを印刷する。4 個は予備。代わりの品はシート「メモ」"),
 ("必須", "ねじ・部材", "M3×10 六角穴付きボルト・M3 ナット（小袋）", "天板（ボルト 2・ナット 2）と電池ぶた（ナット 1）", 3, "各 1 袋", 1, 500, "Amazon（検索）", srch("M3×10 六角穴付きボルト ナット セット"), EST, "手持ちがあれば不要"),
 ("必須", "ねじ・部材", "M3×8 六角穴付き皿ボルト（25 本）", "電池ぶた（1 本）", 1, "25 本", 1, 800, "Amazon（エスコ）", dp("B07612VGGR"), EST, "サイズで M3×8 を選ぶ"),
 ("必須", "ねじ・部材", "M2 タッピングねじ セット（6〜12mm）", "サーボのケース固定 40 本・カメラ 4 本", 44, "1 セット", 1, 1084, "Amazon", dp("B0G3X48L8V"), EST, "長さ 6/8/10/12mm を含むもの"),
 ("必須", "ねじ・部材", "M2.5×6 タッピングねじ", "ラズパイ 4・ドライバ 8・IMU 2（計 14 本）", 14, "1 袋", 1, 600, "Amazon（検索）", srch("M2.5 タッピングねじ 6mm"), EST, ""),
 ("必須", "印刷材料", "PLA フィラメント 1kg（PETG でも可）", "印刷部品 約 510g（試し刷り 12g は別）", 1, "1 kg", 1, 2500, "Amazon（検索）", srch("PLA フィラメント 1.75mm 1kg"), EST, "シート「印刷部品」参照"),
 ("推奨", "センサ・PC", "Raspberry Pi 4 用 ヒートシンク＋ファン", "ラズパイの冷却（天板に通気スリット）", 1, "1 セット", 1, 899, "Amazon", dp("B0C4H752SL"), CHK, "高さ 20mm 以下"),
 ("推奨", "センサ・PC", "8BitDo Ultimate C 2.4G コントローラ", "遠隔操作（受信機をラズパイの USB へ）", 1, "1 台", 1, 4580, "Amazon", dp("B0C2V3QPN7"), CHK, "Raspberry Pi 対応"),
 ("推奨", "安全", "LiPo セーフバッグ", "充電・保管", 1, "1 個", 1, 736, "Amazon", dp("B0C4ZJZKRX"), CHK, ""),
 ("推奨", "安全", "LiPo セルチェッカー／低電圧アラーム", "過放電の防止", 1, "1 個", 1, 500, "Amazon", dp("B00EBNEG3Y"), EST, ""),
 ("推奨", "安全", "ブレードヒューズホルダー 14AWG＋10A ヒューズ", "電池の直後に入れる", 1, "1 セット", 1, 800, "Amazon（検索）", srch("ブレードヒューズホルダー 14AWG 防水"), EST, ""),
 ("推奨", "その他", "ジャンパーワイヤー（メス-メス）", "IMU ⇔ ラズパイ GPIO", 1, "1 袋", 1, 500, "Amazon（検索）", srch("ジャンパーワイヤー メス メス 20cm"), EST, ""),
 ("推奨", "その他", "強力両面テープ・結束バンド", "降圧コンバータの固定・配線の整理", 1, "1 式", 1, 800, "Amazon（検索）", srch("強力両面テープ 耐熱 結束バンド 小"), EST, ""),
 ("任意", "電源", "USB-PD 充電器 65W", "PD60 の電源（持っていなければ）", 1, "1 個", 1, 1691, "Amazon", dp("B0CZ3C9HYG"), EST, ""),
 ("任意", "ねじ・部材", "M3×6 六角穴付きボタンボルト（100 本）", "サーボホーンの固定 96 本", 96, "100 本", 1, 800, "Amazon（検索）", srch("M3×6 六角穴付きボタンボルト ステンレス 100本"), EST, "サーボ付属のねじが使えれば不要"),
 ("任意", "その他", "STS3215 用 3 ピン延長ケーブル", "付属 150mm で届かない箇所（股→ひざなど）", 4, "1 式", 1, 1200, "Amazon（検索）", srch("STS3215 延長ケーブル 3pin"), EST, ""),
 ("任意", "その他", "カメラ用フラットケーブル 300mm（15 ピン）", "付属 200mm で届かない場合", 1, "1 本", 1, 600, "Amazon（検索）", srch("Raspberry Pi カメラ ケーブル 300mm 15pin"), EST, ""),
]
alts = [
 ("代替", "サーボ・駆動", "RCmall STS3215 12V（6 個セット）× 2", "上の 2 個セット × 6 の代わり", 12, "6 個", 2, 19500, "Amazon（検索）", srch("RCmall STS3215 12V 6個"), "検索時に確認（¥18,525〜19,500 の幅）", "在庫・価格しだいでこちらが安い"),
]

wb = Workbook()
ws = wb.active
ws.title = "購入リスト"
ws["A1"] = "4 脚ロボット（ラズパイ 4 + STS3215 × 12）購入リスト"
ws["A1"].font = F(bold=True, size=14)
ws["A2"] = "価格は 2026 年 12 月 3 日の検索時点の税込価格で、変動します。「目安（未確認）」は商品ページで価格を確かめられなかったもの。送料は含みません。"
ws["A3"] = "青い文字（購入数・単価）は変更できる入力です。小計と合計は式で自動計算されます。手持ちのラズパイ 4・microSD・工具は含めていません。"
for c in ("A2", "A3"):
    ws[c].font = F(size=10, color="555555")
hdr = ["No", "区分", "カテゴリ", "品名", "仕様・用途", "必要数", "購入単位", "購入数", "単価（税込・円）", "小計（円）", "購入先", "リンク", "価格", "備考"]
H = 5
for j, h in enumerate(hdr, 1):
    c = ws.cell(H, j, h)
    c.font = F(bold=True)
    c.fill = HEAD_FILL
    c.border = BOX
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
r = H + 1
first = r
for n, it in enumerate(items, 1):
    kind, cat, name, use, need, unit, buy, price, shop, link, chk, note = it
    vals = [n, kind, cat, name, use, need, unit, buy, price, f"=H{r}*I{r}", shop, "開く", chk, note]
    for j, v in enumerate(vals, 1):
        c = ws.cell(r, j, v)
        c.font = F(size=10)
        c.border = BOX
        c.alignment = Alignment(vertical="top", wrap_text=True)
    ws.cell(r, 8).font = F(size=10, color=BLUE)
    ws.cell(r, 9).font = F(size=10, color=BLUE)
    ws.cell(r, 9).number_format = '"¥"#,##0'
    ws.cell(r, 10).number_format = '"¥"#,##0'
    lc = ws.cell(r, 12)
    lc.hyperlink = link
    lc.font = F(size=10, color="0563C1", underline="single")
    if chk == EST:
        ws.cell(r, 13).font = F(size=10, color="B45F06")
    r += 1
last = r - 1
r += 1
totals = [("必須 の合計", f'=SUMIF($B${first}:$B${last},"必須",$J${first}:$J${last})'),
          ("推奨 の合計", f'=SUMIF($B${first}:$B${last},"推奨",$J${first}:$J${last})'),
          ("任意 の合計", f'=SUMIF($B${first}:$B${last},"任意",$J${first}:$J${last})'),
          ("必須＋推奨（おすすめの購入額）", None),
          ("すべて買った場合", f"=SUM($J${first}:$J${last})")]
trow = {}
for label, f in totals:
    ws.cell(r, 4, label).font = F(bold=True)
    trow[label] = r
    if f is None:
        f = f"=J{trow['必須 の合計']}+J{trow['推奨 の合計']}"
    c = ws.cell(r, 10, f)
    c.number_format = '"¥"#,##0'
    c.font = F(bold=True)
    for j in range(1, 15):
        ws.cell(r, j).fill = KEY_FILL if label.startswith("必須＋推奨") else TOTAL_FILL
        ws.cell(r, j).border = BOX
    r += 1
r += 1
ws.cell(r, 1, "代替案（合計には含めません）").font = F(bold=True)
r += 1
for it in alts:
    kind, cat, name, use, need, unit, buy, price, shop, link, chk, note = it
    vals = ["-", kind, cat, name, use, need, unit, buy, price, f"=H{r}*I{r}", shop, "開く", chk, note]
    for j, v in enumerate(vals, 1):
        c = ws.cell(r, j, v)
        c.font = F(size=10)
        c.border = BOX
        c.alignment = Alignment(vertical="top", wrap_text=True)
    ws.cell(r, 8).font = F(size=10, color=BLUE)
    ws.cell(r, 9).font = F(size=10, color=BLUE)
    ws.cell(r, 9).number_format = '"¥"#,##0'
    ws.cell(r, 10).number_format = '"¥"#,##0'
    ws.cell(r, 12).hyperlink = link
    ws.cell(r, 12).font = F(size=10, color="0563C1", underline="single")
    alt_row = r
    r += 1
ws.cell(r, 4, "代替案を使ったときの 必須＋推奨").font = F(bold=True)
c = ws.cell(r, 10, f"=J{trow['必須＋推奨（おすすめの購入額）']}-J{first}+J{alt_row}")
c.number_format = '"¥"#,##0'
c.font = F(bold=True)
for j in range(1, 15):
    ws.cell(r, j).fill = TOTAL_FILL
    ws.cell(r, j).border = BOX
ws.cell(r, 14, "1 行目（2 個セット × 6）を代替案に置き換えた額").font = F(size=10)
widths = [5, 7, 12, 34, 30, 8, 9, 8, 13, 12, 16, 7, 13, 36]
for j, w in enumerate(widths, 1):
    ws.column_dimensions[get_column_letter(j)].width = w
ws.freeze_panes = ws.cell(H + 1, 5)
ws.cell(H, 9).comment = Comment("2026/12/3 に Amazon.co.jp の検索結果・商品ページで確認した税込価格。価格は日々変わります。", "Claude")

# ---- 印刷部品
HERE = Path(__file__).resolve().parent
rep = json.load(open(HERE.parent / "out" / "report.json", encoding="utf-8"))
ps = wb.create_sheet("印刷部品")
ps["A1"] = "印刷部品（STL は stl/ フォルダ。印刷の向きに回転済み）"
ps["A1"].font = F(bold=True, size=14)
ps["A2"] = "質量は 体積 × 密度 × 実効充填率（PLA 1.24 g/cm³・充填率 0.45〜0.65）の目安。プリンタ 256×256mm で全部品サポートなし（ブリッジのみ）を検査済み。"
ps["A2"].font = F(size=10, color="555555")
ph = ["No", "STL ファイル", "説明", "個数", "材料", "1 個の質量 g", "合計 g", "印刷高さ mm", "サポート", "ブリッジ", "備考"]
for j, h in enumerate(ph, 1):
    c = ps.cell(4, j, h)
    c.font = F(bold=True); c.fill = HEAD_FILL; c.border = BOX
    c.alignment = Alignment(horizontal="center", wrap_text=True)
rr = 5
pfirst = rr
notes = {"shank": "立てて印刷。ブリムを付ける", "thigh": "立てて印刷。ブリムを付ける", "shoulder": "上面をベッドに（さかさま）",
         "chassis": "トンネルの天井と窓の上はブリッジ（最大 約 38mm）", "fit_gauge": "最初に 1 個。サーボとゴムキャップのはめ合いを確認（合計には含めない）"}
k = 1
for name, d in rep["parts"].items():
    if d["kind"] != "printed":
        continue
    pr = d["print"]
    vals = [k, f"{name}.stl", d["desc"], d["qty"], d["material"], d["mass_g"], f"=D{rr}*F{rr}", pr["height_mm"],
            pr["overhang"]["needs_support"], pr["overhang"]["bridges"], notes.get(name, "")]
    for j, v in enumerate(vals, 1):
        c = ps.cell(rr, j, v)
        c.font = F(size=10); c.border = BOX
        c.alignment = Alignment(vertical="top", wrap_text=True)
    ps.cell(rr, 6).number_format = "0.0"
    ps.cell(rr, 7).number_format = "0.0"
    k += 1
    rr += 1
plast = rr - 1
rr += 1
ps.cell(rr, 3, "部品の数（合計）").font = F(bold=True)
ps.cell(rr, 4, f"=SUM(D{pfirst}:D{plast})").font = F(bold=True)
rr += 1
ps.cell(rr, 3, "PLA（または PETG）の合計 g").font = F(bold=True)
ps.cell(rr, 7, f'=SUMIF(E{pfirst}:E{plast},"PLA",G{pfirst}:G{plast})').font = F(bold=True)
ps.cell(rr, 7).number_format = "0"
pla_row = rr
rr += 2
ps.cell(rr, 3, "印刷の速さの仮定 PLA（g/時）")
ps.cell(rr, 7, 18).font = F(color=BLUE)
pla_speed = rr
ps.cell(rr, 11, "Bambu の標準設定（0.2mm 層）の概算。機種・設定で変わります").font = F(size=9, color="555555")
rr += 1
ps.cell(rr, 3, "印刷時間の目安（時間）").font = F(bold=True)
ps.cell(rr, 7, f"=G{pla_row}/G{pla_speed}").font = F(bold=True)
ps.cell(rr, 7).number_format = "0.0"
for j, w in enumerate([5, 22, 44, 7, 8, 12, 10, 12, 9, 9, 28], 1):
    ps.column_dimensions[get_column_letter(j)].width = w
ps.freeze_panes = "C5"

# ---- ねじ・締結
fs = wb.create_sheet("ねじ・締結")
fs["A1"] = "ねじ・ナットの使い道と本数（熱圧入インサートは使いません）"
fs["A1"].font = F(bold=True, size=14)
fh = ["場所", "ねじ", "本数", "ナット", "備考"]
for j, h in enumerate(fh, 1):
    c = fs.cell(3, j, h)
    c.font = F(bold=True); c.fill = HEAD_FILL; c.border = BOX
fasteners = [
 ("サーボホーン（12 関節 × 両面 × 4）", "M3×6", 96, 0, "サーボ付属のねじが使えればそれで可。M3×8 以上はケースに当たるので使わない"),
 ("外転サーボの抜け止め（4 × 2）", "M2×6 タッピング", 8, 0, "サーボ付属のねじ。鼻先の深い穴から。脚ひと組を胴体のトンネルへ差し込んだあとに締める"),
 ("股サーボのケース（4 × 4）", "M2×6 タッピング", 16, 0, "サーボ付属のねじ。内側の 2 本は肩の丸穴からドライバーを入れる"),
 ("ひざサーボのケース（4 × 4）", "M2×10 タッピング", 16, 0, "太ももの両側に 2 列の穴がある。サーボの穴と合う列を使う。奥に当たったら無理に締めない"),
 ("カメラ本体（4）", "M2×6 タッピング", 4, 0, "カメラ側から、覆いの中のカメラ台へ"),
 ("天板（2）", "M3×10", 2, 2, "後ろは爪。ナットは柱の横の溝へ差し込む"),
 ("電池ぶた（1）", "M3×8 皿", 1, 1, "後ろは爪。ナットは胴体の中から六角の穴へ落とし込む"),
 ("ラズパイ 4（4）", "M2.5×6 タッピング", 4, 0, "床の柱（Φ2.3 下穴）"),
 ("ドライバ基板（2 × 4）", "M2.5×6 タッピング", 8, 0, "側壁のボス"),
 ("IMU（2）", "M2.5×6 タッピング", 2, 0, "床の柱"),
]
fr = 4
for row in fasteners:
    for j, v in enumerate(row, 1):
        c = fs.cell(fr, j, v)
        c.font = F(size=10); c.border = BOX
        c.alignment = Alignment(vertical="top", wrap_text=True)
    fr += 1
fs.cell(fr, 1, "合計").font = F(bold=True)
fs.cell(fr, 3, f"=SUM(C4:C{fr-1})").font = F(bold=True)
fs.cell(fr, 4, f"=SUM(D4:D{fr-1})").font = F(bold=True)
for j, w in enumerate([32, 22, 8, 10, 60], 1):
    fs.column_dimensions[get_column_letter(j)].width = w

# ---- メモ
ms = wb.create_sheet("メモ")
ms["A1"] = "メモ"
ms["A1"].font = F(bold=True, size=14)
memo = [
 ("手持ち（購入リストに含めない）", "Raspberry Pi 4、microSD カード、はんだごて・六角レンチなどの工具"),
 ("総質量（設計計算）", f"約 {rep['mass']['total_g']:.0f} g（購入品の質量は目安）"),
 ("サーボの余裕（設計計算）", next(c['summary'] for c in rep['checks'] if c['name'] == '関節トルク')),
 ("稼働時間の目安", next(c['summary'] for c in rep['checks'] if c['name'] == '電源と稼働時間の目安')),
 ("関節の可動範囲（干渉なしを検査済み）", "外転 −30〜+30°（股の高さ 70mm 以下は ±12°）、股 −95〜+95°、ひざ −15〜+155°"),
 ("立ち姿勢", "足先を股の真下より 17mm 後ろ（ひざが後ろ向きで重心が後ろに寄るため）"),
 ("配線", "脚ごとに ドライバ → 外転 → 股 → ひざ のデイジーチェーン。電池 → ヒューズ → スイッチ → 分岐 → ドライバ 2 枚＋降圧コンバータ"),
 ("足先のゴムキャップの代わりの品", "内径 16mm の椅子脚キャップなら使えます。例: ゴム通 KP-622（EPDM、内径 16×外径 22.5×高さ 26、底 約 8mm）、和気産業 GT-512（内径 16×深さ 28、底 約 4mm。樹脂製でゴムより滑りやすい見込み）。底の厚みに合わせて cap_bottom を直してください"),
 ("価格について", "2026/12/3 の検索結果。Amazon の価格・在庫は日々変わるので、購入前に必ず確認してください"),
]
for i, (a, b) in enumerate(memo, 3):
    ms.cell(i, 1, a).font = F(bold=True, size=10)
    ms.cell(i, 2, b).font = F(size=10)
    ms.cell(i, 2).alignment = Alignment(wrap_text=True, vertical="top")
ms.column_dimensions["A"].width = 34
ms.column_dimensions["B"].width = 100

for wsx in wb.worksheets:
    wsx.sheet_view.showGridLines = False
    wsx.page_setup.orientation = "landscape"
    wsx.page_setup.paperSize = wsx.PAPERSIZE_A4
    wsx.sheet_properties.pageSetUpPr.fitToPage = True
    wsx.page_setup.fitToWidth = 1
    wsx.page_setup.fitToHeight = 0
out = HERE.parent / "quadruped_BOM.xlsx"
wb.save(out)
print(out)
