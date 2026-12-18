"""コマンドライン
  python -m kenzu build  <project.py> [-o 出力先] [--set 名前=値 ...] [--no-images] [--no-motions] [--no-cache] [--fem] [--no-refs] [--no-exporters]
  python -m kenzu part   <project.py> 部品名 ... [--img] [--set 名前=値 ...]     部品だけ作って検査する（数秒で済む確かめ用）
  python -m kenzu params <project.py>
  python -m kenzu view   <project.py> <姿勢名> [--focus x0,x1,y0,y1,z0,z1] [--only 名前の一部 ...] [-o 画像.png]
  python -m kenzu render <project.py> <姿勢名> [--view iso|front|side|top|back|iso_back] [--hide ...] [--ghost ...] [-o 画像.png]
  python -m kenzu rom    <project.py> 関節 ... [--pose stand] [--lo -180] [--hi 180] [--step 2]   可動範囲（当たるまで動かす）
  python -m kenzu refcheck <project.py> [--poses 姿勢名 ...|--all]          公式の外形との照合（kenzu.ref）
  python -m kenzu fem    <project.py> [部品名 ...] [--h 1.5] [-o fem.md]        有限要素法（kenzu.fem、gcc が必要）
  python -m kenzu urdf   <project.py> [-o 出力フォルダ] [--no-verify]   （project.robot が必要）
  python -m kenzu clean  <project.py>                                    キャッシュ（.kenzu_cache）を消す
  python -m kenzu mcp    [--root フォルダ]                               AI エージェント向けの MCP サーバー（標準入出力）

関節は姿勢の辞書のキー。値がタプルなら「キー.番号」（例 LL.3 = 左脚の 4 番目の関節）。
"""
import argparse
import json
import time
from pathlib import Path

from .build import build, load_project


def _sets(x):
    x.add_argument("--set", nargs="*", default=[], metavar="名前=値")


def parser():
    ap = argparse.ArgumentParser(prog="kenzu")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="部品を作って検査し、STEP/STL/画像/レポートを出力")
    b.add_argument("project")
    b.add_argument("-o", "--out", default=None)
    _sets(b)
    b.add_argument("--no-images", action="store_true")
    b.add_argument("--no-motions", action="store_true")
    b.add_argument("--no-cache", action="store_true", help="キャッシュを使わず全部作り直す")
    b.add_argument("--fem", action="store_true", help="有限要素法の検査も行う（project.fem_cases）")
    b.add_argument("--no-refs", action="store_true", help="公式の外形との照合を省く")
    b.add_argument("--no-exporters", action="store_true", help="書き出しのプラグイン（kenzu.exporters）を使わない")
    q = sub.add_parser("part", help="部品だけ作って検査する")
    q.add_argument("project")
    q.add_argument("names", nargs="+")
    q.add_argument("--img", action="store_true", help="部品の確認画像も作る")
    q.add_argument("-o", "--out", default=None)
    _sets(q)
    p = sub.add_parser("params", help="パラメータ一覧")
    p.add_argument("project")
    v = sub.add_parser("view", help="姿勢の拡大図（干渉の場所を自動で拡大）")
    v.add_argument("project")
    v.add_argument("pose")
    v.add_argument("--focus", default=None, help="x0,x1,y0,y1,z0,z1 [mm]")
    v.add_argument("--only", nargs="*", default=None, help="インスタンス名に含まれる文字列で絞り込み")
    _sets(v)
    v.add_argument("-o", "--out", default=None)
    r = sub.add_parser("render", help="見た目のよい組立図（PyVista が必要）")
    r.add_argument("project")
    r.add_argument("pose")
    r.add_argument("--view", default="iso")
    r.add_argument("--hide", nargs="*", default=[])
    r.add_argument("--ghost", nargs="*", default=[])
    r.add_argument("--zones", action="store_true")
    r.add_argument("--size", default="1600x1100")
    _sets(r)
    r.add_argument("-o", "--out", default=None)
    m = sub.add_parser("rom", help="関節を当たるまで動かして可動範囲を調べる")
    m.add_argument("project")
    m.add_argument("joints", nargs="+")
    m.add_argument("--pose", default=None, help="基準の姿勢（省くと最初の姿勢）")
    m.add_argument("--lo", type=float, default=-180)
    m.add_argument("--hi", type=float, default=180)
    m.add_argument("--step", type=float, default=2)
    m.add_argument("--json", default=None, help="結果を JSON で書く")
    _sets(m)
    c = sub.add_parser("refcheck", help="購入品の公式の外形（Ref）との照合")
    c.add_argument("project")
    c.add_argument("--poses", nargs="*", default=None)
    c.add_argument("--all", action="store_true", help="すべての姿勢で調べる")
    _sets(c)
    f = sub.add_parser("fem", help="有限要素法で印刷部品の応力を見積もる（project.fem_cases、gcc が必要）")
    f.add_argument("project")
    f.add_argument("parts", nargs="*")
    f.add_argument("--h", type=float, default=None, help="ボクセルの大きさ mm（既定 project.fem_h）")
    f.add_argument("-o", "--out", default=None)
    _sets(f)
    u = sub.add_parser("urdf", help="シミュレーション用の URDF / MJCF を書き出す（project.robot が必要）")
    u.add_argument("project")
    u.add_argument("-o", "--out", default=None)
    u.add_argument("--no-verify", action="store_true")
    _sets(u)
    k = sub.add_parser("clean", help="キャッシュを消す")
    k.add_argument("project")
    s = sub.add_parser("mcp", help="MCP サーバー（標準入出力）。Claude などのエージェントから kenzu を道具として使う")
    s.add_argument("--root", default=".", help="プロジェクトを探すフォルダ（これより外は開かない）")
    return ap


def part_check(prj, names, out, images=False, log=print):
    """部品だけを作って検査する（build の部品の部分だけ。姿勢・組立・独自検査は行わない）"""
    unknown = [n for n in names if n not in prj.parts]
    if unknown:
        raise SystemExit(f"部品が見つかりません: {', '.join(unknown)}（候補: {', '.join(prj.parts)}）")
    keep = {"poses": prj.poses, "motions": prj.motions, "assemblies": prj.assemblies, "checks": prj.checks, "renders": prj.renders,
            "layout_fn": prj.layout_fn, "fem_fn": prj.fem_fn, "parts": prj.parts}
    try:
        prj.parts = {n: d for n, d in prj.parts.items() if n in names}
        prj.poses, prj.motions, prj.assemblies, prj.checks, prj.renders, prj.layout_fn = {}, [], [], {}, [], None
        return build(prj, out, images=images, motions=False, log=log, refs=False)
    finally:
        for a, v in keep.items():
            setattr(prj, a, v)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "mcp":
        from .mcp_server import serve
        serve(Path(a.root))
        return
    prj = load_project(a.project)
    root = Path(a.project).resolve().parent
    if a.cmd == "clean":
        from .cache import clean
        n = clean(root)
        print(f"キャッシュを消しました（{n / 1e6:.1f} MB）")
        return
    if a.cmd == "params":
        for x in prj.p.items():
            print(f"{x.name:18s} = {x.value!s:8s} {x.unit:4s} {x.desc}")
        return
    ov = dict(s.split("=", 1) for s in a.set)
    for kk, vv in ov.items():
        prj.p.set(kk, vv)
    if a.cmd == "urdf":
        from .robot import export
        if getattr(prj, "robot", None) is None:
            raise SystemExit("project.robot（RobotSpec）が定義されていません")
        out = Path(a.out) if a.out else root / "out" / "urdf"
        rep = export(prj, out, verify=not a.no_verify)
        print(out)
        raise SystemExit(0 if not rep["problems"] else 1)
    if a.cmd == "render":
        from . import hq
        if not hq.available():
            raise SystemExit("PyVista がありません: pip install pyvista")
        out = Path(a.out) if a.out else root / "out" / "img" / f"render_{a.pose}_{a.view}.png"
        w, h = (int(x) for x in a.size.lower().split("x"))
        hq.render_pose(prj, a.pose, out, view=a.view, hide=a.hide, ghost=a.ghost, zones=a.zones, size=(w, h))
        print(out)
        return
    if a.cmd == "view":
        from .viewpose import view_pose
        out = Path(a.out) if a.out else root / "out" / "img" / f"view_{a.pose}.png"
        focus = tuple(float(x) for x in a.focus.split(",")) if a.focus else None
        view_pose(prj, a.pose, out, focus=focus, only=a.only, overrides={})
        print(out)
        return
    if a.cmd == "part":
        out = Path(a.out) if a.out else root / "out" / "parts"
        t = time.time()
        rep = part_check(prj, a.names, out, images=a.img)
        print(f"（{time.time() - t:.1f} 秒）→ {out}")
        raise SystemExit(0 if rep["ok"] else 1)
    if a.cmd == "rom":
        from .rom import sweep
        if not prj.poses or prj.layout_fn is None:
            raise SystemExit("姿勢（project.poses と project.layout）が必要です")
        pose = a.pose or next(iter(prj.poses))
        R = []
        for j in a.joints:
            print(f"{j}（姿勢 {pose} から）")
            R.append(sweep(prj, j, pose, a.lo, a.hi, a.step, log=print))
        if a.json:
            Path(a.json).write_text(json.dumps(R, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        return
    if a.cmd == "refcheck":
        from .ref import check
        poses = list(prj.poses) if a.all else a.poses
        r = check(prj, poses, log=print)
        for x in r["skipped"]:
            print("  " + x)
        for x in r["problems"]:
            print("✗ " + x)
        if not r["parts"]:
            print("公式の外形（Ref）を結び付けた購入品がありません" if not r["skipped"] else "照合できた部品がありません")
        raise SystemExit(0 if not r["problems"] else 1)
    if a.cmd == "fem":
        from . import fem
        if prj.fem_fn is None:
            raise SystemExit("荷重の場合（@project.fem_cases）が定義されていません")
        R, md = fem.run(prj, a.parts or None, a.h)
        out = Path(a.out) if a.out else root / "out" / "fem.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        lo = min(R, key=lambda x: x["sf"])
        print(f"最小の安全率 {lo['sf']:.2f}: {lo['part']} / {lo['case']} → {out}")
        raise SystemExit(0 if lo["sf"] >= prj.fem_min_sf else 1)
    out = Path(a.out) if a.out else root / "out"
    rep = build(prj, out, images=not a.no_images, motions=not a.no_motions, use_cache=not a.no_cache, fem=a.fem, refs=not a.no_refs, exporters=not a.no_exporters)
    raise SystemExit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
