# kenzu（検図）— Claude が作り、Claude が使う「コードで書く CAD」

[English](README.md) | 日本語

名前は、図面を製作に回す前に確かめる「検図」から。このフレームワークは、`projects/` のロボットを設計する対話の中で
Anthropic の AI モデル [Claude](https://www.anthropic.com/claude) が設計・実装しました。有志のプロジェクトで、Anthropic の公式のものではありません。

build123d（OpenCascade）を土台に、AI が **設計 → 自動検査 → 図で確認 → 修正** を
自分で回せるようにした小さなフレームワークです。部品 1 個から、ロボットのような
多部品・多関節の組立まで同じ書き方で扱えます。

## できること

| 機能 | 内容 |
|---|---|
| パラメータ管理 | 寸法を名前・説明・単位つきで 1 か所に定義。部品は全部ここを参照するので、1 つ変えると関係する部品がすべて追従 |
| 部品 | 「パラメータ → 形状」の関数として書く。種類は `printed`（印刷）/ `purchased`（購入品の外形）/ `zone`（配線・ねじ頭などの立入禁止領域）/ `mass`（ねじ・配線など質量だけの点。干渉検査には入らない） |
| 鏡像部品 | `project.mirrored("thigh_in", "thigh_in_m")` で左右反転版を登録（印刷の向きも自動で鏡像に） |
| 印刷の向き | 部品ごとに `print_rotation` を指定。STL は自動でベッドに置いた向きで出力 |
| 印刷性の検査 | 下向きの面を調べ、**小さな張り出し / ブリッジ / サポートが必要** を自動判定。薄い壁の窓の上（両端だけ支えられた帯）もブリッジとして扱う |
| 薄い壁の検査 | 表面から内側へ光線を飛ばして肉厚を測り、`min_wall_mm`（既定 0.8）未満の薄皮・薄板の場所を報告（穴の角の尖りは数えない） |
| ベッドに収まるか | `project.bed = (256, 256, 256)` を設定すると、印刷の向きで収まるかを検査 |
| 動きの検査 | 差し込み・ひねりなどの動きを状態の列で定義し、全状態で部品同士の**干渉体積と最小すき間**を計算 |
| 姿勢と多部品の干渉 | `@project.layout` で「姿勢 → 部品の配置（4×4 行列）」を書き、`project.poses` の全姿勢で全部品の組み合わせを Manifold で高速に干渉検査 |
| 質量と重心 | 印刷品は体積 × 密度 × 充填率（`shell=2.0, infill=0.4` と書けば「外壁 2 mm ＋ 中身 40%」で計算）、購入品は `mass_g` から合計と重心を計算 |
| 独自の検査 | `@project.check("名前")` で、重心・関節トルク・電源などの設計計算を検査として追加 |
| 確認用の図 | 部品（3 方向＋断面、張り出し面を色分け）、動きの断面、姿勢ごとの組立図、干渉箇所の拡大図、見た目のよい組立図 |
| レポート | `report.json`（機械向け）と `report.md`（人向け）。CLI の出力は 1 行ずつの要約 |
| 出力 | STEP（部品・組立）・STL（印刷の向き）。ほかの形式は書き出しのプラグインで足せる（下を参照） |
| 差分ビルド | 部品ごとに「関数の書かれたファイルと、そこから import するファイル・読んだパラメータ・kenzu の版」からキーを作り、変わった部品だけ作り直す。検査の結果・干渉の組（同じ部品の組が同じ相対位置なら姿勢が違っても 1 回）・画像・組立の STEP も使い回す（`.kenzu_cache/`） |
| 複数モジュール | 大きなプロジェクトは `project.py` から同じフォルダの中のモジュール（`hum/leg.py` など）を import して書ける。読み直すたびにそれらも読み直し、別のプロジェクトのモジュールとは混ざらない |
| 可動範囲 | `python -m kenzu rom <project> LL.3` で関節を当たるまで動かし、両側の限界と当たる部品の組を出す |
| 公式の外形との照合 | 購入品に `ref=Ref("vendor/RS04.step", M=...)` を結び付けると、メーカーの外形が kenzu の簡略形からどれだけはみ出すか、組立の中で印刷部品に食い込まないかを調べる（ファイルが無ければ省略。配布できないデータは `$環境変数` の場所に置ける） |
| 有限要素法 | `@project.fem_cases` に「部品 → 固定する所・荷重」を書くと、ボクセル FEM（C で解く、要 gcc）で印刷の層の向きを考えた安全率を出す。`build --fem` で合否に入れる |
| MCP サーバー | `python -m kenzu mcp --root projects` で、Claude Code などのエージェントから kenzu の道具（ビルド・部品の検査・画像・可動範囲・FEM・URDF）を直接呼べる |
| シミュレーション | `project.robot = RobotSpec(...)` で関節の木を書くと、URDF と MuJoCo 用 MJCF を書き出す。リンクの質量・重心・慣性は部品から計算し、書き出すたびに URDF の順運動学を kenzu の配置と照合、MuJoCo で立てて確認。平行リンクのように他の関節に連れて動く関節は `Joint(..., mimic=("相手の関節", 倍率))` |

## 使い方

```bash
pip install -e .                       # 初回のみ。見た目の組立図も使うなら pip install -e ".[render]"、MCP は ".[mcp]"、シミュレーションは ".[sim]"
python -m kenzu build  projects/quadruped/project.py                  # ビルド＋全検査（out/ に出力。2 回目からは変わった所だけ）
python -m kenzu build  projects/quadruped/project.py --no-cache       # 全部作り直す（python -m kenzu clean <project> でキャッシュを消す）
python -m kenzu part   projects/quadruped/project.py thigh shank --img # 部品だけ作って検査（数秒）
python -m kenzu build  projects/quadruped/project.py --set L1=110 -o out_long
python -m kenzu params projects/quadruped/project.py                  # パラメータ一覧
python -m kenzu view   projects/quadruped/project.py abd_in_crouch    # 干渉している場所を自動で拡大して描く
python -m kenzu view   projects/quadruped/project.py stand --focus 20,135,10,125,-120,45
python -m kenzu render projects/quadruped/project.py stand --view iso --hide top_cover --ghost chassis
python -m kenzu urdf   projects/quadruped/project.py                  # URDF / MJCF（pip install mujoco yourdfpy で検証つき）
python -m kenzu build  projects/humanoid/project.py --no-images       # 1.6 m ヒューマノイド（初回 2 分弱、2 回目から数十秒）
python -m kenzu rom    projects/humanoid/project.py LL.3 RA.1 --step 1 # 可動範囲（当たるまで動かす）
python -m kenzu fem    projects/humanoid/project.py hip_bracket       # 有限要素法（out/fem.md）
python -m kenzu refcheck projects/humanoid/project.py --all            # 公式の外形との照合
python -m kenzu mcp    --root projects                                 # MCP サーバー（標準入出力）
python -m pytest tests                                                # kenzu 自身のテスト（1 分ほど）
```

MCP サーバーを Claude Code に登録する例: `claude mcp add kenzu -- python -m kenzu mcp --root /path/to/projects`。
道具は projects / params / build / check_parts / part_image / pose_view / rom / refcheck / fem / export_robot / report です。
project.py は Python として実行されるので、信頼できるフォルダだけを `--root` にしてください。

### キャッシュについて
- 置き場所は `project.py` の隣の `.kenzu_cache/`（git には入れないでください。`.gitignore` 済み）。
- 部品の関数が、プロジェクトの外のデータファイル（STEP の寸法表など）を読むときは `@project.part(deps=("data/table.csv",))` と書くと、そのファイルが変わったときにも作り直します。
- パラメータは「前回その部品の関数が読んだもの」を覚えておき、その値が変わったときだけ作り直します。`p.get("名前", 既定値)` も記録されます。
- 乱数を使う部品（乱数の種を決めていないもの）は、キャッシュすると毎回同じ形になります。

終了コードは、すべての検査に合格すれば 0、問題があれば 1 です。

### 書き出しのプラグイン

ほかの形式（自作のビューアー用のシーン、3MF など）は、kenzu を直さずにプラグインで足せます。
プラグインは `name` と、次のメソッドのどちらか（両方でも）を持ち、書いたファイルのパスのリストを返します。

```python
class MyViewer:
    name = "myviewer"                                     # out/myviewer/ に書く

    def print_layout(self, prj, out, parts):              # parts: [(部品名, 印刷の向きの形, 色)]
        ...
    def assembly(self, prj, out, name, insts, shapes):    # 最初の姿勢と project.assembly(...) の組立。insts は 4×4 行列つき、shapes は部品名 → 形
        ...
```

`project.py` で `project.exporters.append(MyViewer())` と書くか、パッケージの entry point で全プロジェクトに登録します。

```toml
[project.entry-points."kenzu.exporters"]
myviewer = "my_package:MyViewer"
```

結果はほかと同じくキャッシュされます（形・配置・プラグインのソースが変わったときだけ作り直す）。`build --no-exporters` で使わずにビルドできます。

## プロジェクトの書き方（最小例）

```python
from build123d import *
from kenzu import Project

project = Project("example", title="例")
p = project.p
project.param("hole_d", 10.0, "穴の直径")
project.param("clearance", 0.25, "片側のすき間")

@project.part(color="#7a8ea8", desc="受け側", print_rotation=(0, 0, 0))
def base(p):
    return Box(30, 30, 5) - Cylinder(p.hole_d / 2, 10)

@project.part(color="#e08a3c", desc="差し込む側")
def pin(p):
    return Pos(0, 0, -2.5) * Cylinder(p.hole_d / 2 - p.clearance, 5)

project.motion("insert", moving="pin", fixed="base",
               states=[(f"z={z}", Pos(0, 0, z)) for z in (5, 2, 0)])
project.note("仮定や未計測の値はここに書くとレポートに残る")
```

### 多部品・多関節（`projects/quadruped` を参照）

```python
from kenzu.assembly import Inst, T, Rx, Ry, Rz, frame

@project.part(kind="purchased", mass_g=55.0, desc="サーボ（外形）", qty=12)
def servo(p): ...

@project.part(kind="zone", desc="コネクタと配線の逃げ")
def servo_plug(p): ...

@project.layout
def layout(p, pose):                      # 姿勢 → [Inst(インスタンス名, 部品名, 4x4 行列, グループ)]
    return [Inst("FL_hip", "servo", T(100, 40, 0) @ Ry(pose["FL"][1]), "FL"), ...]

project.poses = {"stand": {...}, "crouch": {...}}       # 全姿勢で全部品を干渉検査
project.pose_ignore = [("servo", "servo_plug")]          # 検査しない組（部品名・インスタンス名・グループ名）
project.pose_render = ["stand", "crouch"]                # 図を描く姿勢

@project.check("重心と支持")
def check_com(ctx):
    insts = ctx.layout("stand")
    m, com, _ = ctx.mass_properties(insts)
    hits = ctx.collisions(insts)          # 独自の検査からも、同じ干渉の計算（キャッシュつき）を使える
    return {"ok": ..., "summary": f"質量 {m:.0f} g ..."}
```

### 公式の外形・有限要素法（`projects/humanoid` と `tests/mini` を参照）

```python
from kenzu import Ref

@project.part(kind="purchased", mass_g=1420, ref=Ref("$KENZU_VENDOR/RS04.step", M=T(0, 0, -25) @ Rz(105)))
def rs04(p): ...                          # M は「公式データの座標 → 部品の座標」

project.ref_ignore = [("rs04", "cable_guide")]     # 分かっている食い込み（曲がるケーブルなど）

@project.fem_cases
def fem(p):                               # 部品 → (つながる金属の塊を返す関数 or None, [(状況, 固定する節点, [(荷重の節点, 力 N, モーメント N·m, 作用点 mm)])])
    root = lambda N, m: N[:, 0] < 0.5     # 節点の座標 N (n,3) と、金属の塊の節点か m (n,) → 選ぶか
    tip = lambda N, m: N[:, 0] > 99.5
    return {"beam": (None, [("先端に 10 N", root, [(tip, (0, 0, -10), (0, 0, 0), (100, 0, 0))])])}

project.fem_material = dict(E=3200, nu=0.35, s_layer=49, s_plane=115)    # MPa
project.fem_min_sf = 2.0                  # build --fem でこれ未満の安全率を不合格に
```

FEM は片持ちばりの理論値と比べて、応力・たわみとも 1 割以内で合うことをテストで確かめています（`tests/test_kenzu.py`）。

注意
- 部品は **演算式モード**（`a + b`, `a - b`, `Pos(...) * shape`, `extrude(sketch, h)`）で書いてください。
  `BuildPart`/`BuildSketch` の `with` の中でヘルパー関数を呼ぶと、途中の図形まで自動で足されることがあります。
- `extrude(Plane.XZ * 多角形, ...)` は多角形の巻き方向で押し出しの向きが逆になることがあります。
  向きは `dir=` で明示するか、範囲を指定して置き直すヘルパー（quadruped の `slab_y` / `slab_x`）を使ってください。
- 足し算と引き算を何十回も交互に繰り返すと、OCC のブーリアンが壊れて形が消えることがあります。
  **足す形をまとめて `fuse(*adds)`、引く形をまとめて `cut(*cuts)`** の順にすると安定します（quadruped の `chassis`）。
- 円柱の側面が別の平面にちょうど接する（接線）配置は、メッシュが閉じなくなる原因になります。0.1 mm でもずらすか、はっきり切り抜いてください。

## Claude が使うときの手順

1. 寸法は必ず `project.param()` に。推定値・未計測値は `project.note()` で明記する。
2. `python -m kenzu build ...` を実行し、CLI の要約で合否を見る。
3. 不合格なら `report.json` の該当箇所を読み、**画像を必ず見て**原因を特定する。
   干渉は `python -m kenzu view <project> <姿勢>` で重なりの周りを拡大して確認する。
4. 直したら再ビルド。合格し、画像でも意図どおりなら STL/STEP を渡す。
5. 関節の可動範囲は `python -m kenzu rom` で境目を探し、その範囲の角を `poses` に入れて検査を固定する。
6. 1 つの部品を直している間は `python -m kenzu part <project> <部品名> --img` で数秒ずつ確かめ、最後に build する。
7. ユーザーの実測で寸法が変わったら `--set` で試し、確定したら `param` の既定値を更新する。

## 判定の基準

`project.printer`（印刷）:
- `max_overhang_deg=50`：鉛直からこれより寝ている下向き面を調べる（45° の面は対象外）
- `ok_overhang_mm=2.0`：支えなし距離がこれ以下なら OK
- `max_bridge_mm=15`：水平で、周囲の大部分が支えられているか離れた 2 か所以上で支えられていて、スパンがこれ以下ならブリッジとして可
- `project.min_wall_mm=0.8`：これより薄い壁を報告
- `project.bed_margin=4`：ベッドの縦横から差し引く余裕（合計）

干渉:
- 「接触（すき間 0・重なり 0）」は干渉に数えません。動きの検査は 0.001 mm³、姿勢の検査は 1 mm³ を超える重なりで干渉です。

## 同梱プロジェクト

### `projects/webcam_mount`
Webカメラ底面のツイストロック用プラグと、カメラ側の受け口を再現した確認用ゲージ。
差し込み 7 状態＋ひねり 6 状態で干渉なし。サポート不要（ゲージの天井はスパン 11mm のブリッジ）。

### `projects/quadruped`
Raspberry Pi 4 と STS3215（12V）×12 の 4 脚ロボット（Stanford Pupper 風）。
印刷部品 6 種・15 個（＋試し刷り用 1 種。インサート不要、脚の部品は 4 脚共通）、購入品の外形、配線・ねじ頭の立入禁止領域を含む 80 前後の部品を
18 の姿勢で干渉検査し、部品を差し込む途中の干渉・重心・関節トルク・積層方向の強さ・電源・印刷量も調べます。

### `projects/humanoid`
RobStride の減速機つきモーター ×23 と STS3215 ×4 で動く、全高 1.6 m・27 自由度のヒューマノイド。
1 つのファイルに収まらない大きさなので、`project.py` から `hum/` の中のモジュール（市販品・関節の共通部品・脚・胴体・腕・頭・ねじ・姿勢・検査・URDF）を
読み込む形にしてあります。ねじやピンも実物の長さで置いて、約 270 部品を 26 の姿勢で干渉検査します。
荷重の場合は `hum/fem.py`（`python -m kenzu fem` で解く）。歩行のシミュレーション（`tools/sim_check.py`）、購入リスト（`tools/make_bom.py`）、説明図（`tools/figures.py`）つき。

## 変更の記録

### 0.2
- 差分ビルド（`.kenzu_cache/`）。ヒューマノイド（120 部品・26 姿勢・282 個）の画像なしのビルドが、初回 約 100 秒（0.1 は約 200 秒）、2 回目から約 20 秒。結果は初回と同じ
- 姿勢の干渉検査で、組ごとに部品を毎回置き直していた無駄を直した（初回も約 2 倍速く）
- 薄い壁の検査の点の取り方を固定（ビルドのたびに最小の肉厚の値が揺れていた）
- 複数のプロジェクトを同じプロセスで読んでも、モジュールが混ざらない
- 新しいコマンド: `part`（部品だけの検査）・`rom`（可動範囲）・`refcheck`（公式の外形との照合）・`fem`（有限要素法）・`clean`・`mcp`（MCP サーバー）、`build --no-cache / --fem / --no-refs`
- 有限要素法と公式の外形との照合を、ヒューマノイドの道具から kenzu 本体へ移した（`kenzu.fem`、`kenzu.ref`）
- 独自の検査から干渉の計算を使える `ctx.collisions(insts)`、パラメータの `p.get(名前, 既定値)`
- `pyproject.toml`（`pip install -e .` で `kenzu` コマンド）と、テスト（`tests/`、片持ちばりの理論値との比較つき）
- 特定のビューアー用の JSON の書き出しを本体から外し、書き出しのプラグインの仕組み（`kenzu.exporters`）にした
- 英語の README（`README.md`。日本語は `README.ja.md`）

## 今後足せるもの

ネジ・ナットなど規格部品のライブラリ、3MF 出力、衝突形状の自動生成（凸分解）、
姿勢の干渉検査の並列化（今は 1 コア）。

## ライセンス

MIT（`LICENSE` を参照）。build123d（Apache-2.0）や Open CASCADE（LGPL-2.1、OCP 経由）などの依存ライブラリは別に入れるもので、それぞれのライセンスに従います。
メーカーの CAD データ（RobStride のモーターなど）は含めていません。メーカーから入手して `$KENZU_VENDOR` の下に置いてください。
