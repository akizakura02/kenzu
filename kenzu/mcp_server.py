"""MCP サーバー: Claude などの AI エージェントが kenzu を道具として使えるようにする。

  python -m kenzu mcp --root <プロジェクトのあるフォルダ>

Claude Code での登録の例:
  claude mcp add kenzu -- python -m kenzu mcp --root /path/to/projects

道具（tool）は、プロジェクトの一覧・パラメータ・ビルドと検査・部品だけの検査と画像・姿勢の拡大図・可動範囲・
公式の外形との照合・有限要素法・URDF/MJCF の書き出し・前回のレポートの読み出し。
project には --root からの相対パス（例 "humanoid/project.py"）を渡す。--root より外のファイルは開かない。
ビルドのログは標準エラーへ流し、道具の戻り値には要点だけを返す（全文は out/report.md）。

project.py は Python のコードとして実行される。信頼できるプロジェクトのフォルダだけを --root に指定すること。
"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

try:                                                              # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server, Image
except ImportError:                                               # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server, Image      # type: ignore

INSTRUCTIONS = """kenzu はコードで書く CAD（build123d ベース）。部品は project.py と、そこから import するモジュールに Python で書く。
進め方: projects で一覧 → params でパラメータを見る → コードを直したら check_parts で部品だけを数秒で確かめる → build で全体
（形の健全性・印刷性・全姿勢の干渉・独自検査。変わった部品だけ作り直す）→ 問題があれば pose_view で拡大して直す。
関節の動く範囲は rom、強度は fem、シミュレーション用の書き出しは export_robot。"""


def make_server(root: Path):
    root = Path(root).resolve()
    srv = _Server("kenzu", instructions=INSTRUCTIONS)

    def path(project: str) -> Path:
        p = (root / project).resolve()
        if p.is_dir():
            p = p / "project.py"
        if root not in p.parents or not p.is_file():
            raise ValueError(f"{project} は {root} の中の project.py ではありません")
        return p

    def load(project, set_=None):
        from .build import load_project
        prj = load_project(path(project))
        for k, v in (set_ or {}).items():
            prj.p.set(k, str(v))
        return prj

    @contextlib.contextmanager
    def quiet():
        """print を標準エラーへ（標準出力は MCP の通信に使う）"""
        buf = io.StringIO()

        class Tee(io.TextIOBase):
            def write(self, s):
                buf.write(s)
                sys.stderr.write(s)
                return len(s)

        with contextlib.redirect_stdout(Tee()):
            yield buf

    def tail(text, n=60):
        L = text.strip().splitlines()
        return "\n".join(L if len(L) <= n else ["…"] + L[-n:])

    @srv.tool()
    def projects() -> list[str]:
        """--root の中にある kenzu のプロジェクト（project.py）の一覧"""
        out = []
        for p in sorted(root.rglob("project.py")):
            if any(x in (".kenzu_cache", "out", "__pycache__") or x.startswith(".") for x in p.relative_to(root).parts[:-1]):
                continue
            out.append(str(p.relative_to(root)))
        return out

    @srv.tool()
    def params(project: str) -> list[dict]:
        """パラメータの一覧（名前・値・単位・説明・グループ）"""
        prj = load(project)
        return [dict(name=x.name, value=x.value, unit=x.unit, desc=x.desc, group=x.group) for x in prj.p.items()]

    @srv.tool()
    def build(project: str, set: dict | None = None, images: bool = False, fem: bool = False, no_cache: bool = False) -> dict:
        """部品を作って全部の検査を行い、out/ に STEP・STL・レポートを書く。set でパラメータを上書き（例 {"wall": 2.4}）。
        images=True で確認用の画像も作る（遅い）。戻り値は合否・問題の一覧・検査ごとの要約"""
        from .build import build as _build
        prj = load(project, set)
        out = path(project).parent / "out"
        with quiet() as log:
            rep = _build(prj, out, images=images, fem=fem, use_cache=not no_cache)
        return {"ok": rep["ok"], "problems": rep["problems"][:50], "n_problems": len(rep["problems"]),
                "checks": [{"name": c["name"], "ok": c.get("ok"), "summary": c.get("summary", "")} for c in rep["checks"]],
                "poses": [{"name": p_["name"], "collisions": len(p_["collisions"])} for p_ in rep["poses"]],
                "mass_g": (rep.get("mass") or {}).get("total_g"), "elapsed_s": rep["elapsed_s"],
                "report": str(out / "report.md"), "log_tail": tail(log.getvalue(), 15)}

    @srv.tool()
    def check_parts(project: str, names: list[str], set: dict | None = None) -> dict:
        """部品だけを作って検査する（形の健全性・質量・印刷の向き・張り出し・薄い壁）。数秒で済むので、コードを直すたびに使う"""
        from .__main__ import part_check
        prj = load(project, set)
        with quiet() as log:
            rep = part_check(prj, names, path(project).parent / "out" / "parts")
        return {"ok": rep["ok"], "problems": rep["problems"], "parts": {n: _brief(p_) for n, p_ in rep["parts"].items()}, "log": tail(log.getvalue(), 30)}

    @srv.tool()
    def part_image(project: str, name: str, set: dict | None = None) -> Image:
        """部品の確認画像（4 方向と、印刷の向きで支えの要る面の色分け）"""
        from .__main__ import part_check
        prj = load(project, set)
        out = path(project).parent / "out" / "parts"
        with quiet():
            part_check(prj, [name], out, images=True)
        return Image(path=str(out / "img" / f"part_{name}.png"))

    @srv.tool()
    def pose_view(project: str, pose: str, focus: list[float] | None = None, only: list[str] | None = None, set: dict | None = None) -> Image:
        """姿勢の拡大図。focus=[x0,x1,y0,y1,z0,z1] mm で範囲を指定（省くと干渉の場所を自動で拡大）。only でインスタンス名を絞り込む"""
        from .viewpose import view_pose
        prj = load(project, set)
        out = path(project).parent / "out" / "img" / f"view_{pose}.png"
        with quiet():
            view_pose(prj, pose, out, focus=tuple(focus) if focus else None, only=only, overrides={})
        return Image(path=str(out))

    @srv.tool()
    def rom(project: str, joint: str, pose: str | None = None, lo: float = -180, hi: float = 180, step: float = 2, set: dict | None = None) -> dict:
        """関節を当たるまで動かして可動範囲を調べる。joint は姿勢の辞書のキー（タプルなら "LL.3" のように番号を付ける）"""
        from .rom import sweep
        prj = load(project, set)
        with quiet():
            return sweep(prj, joint, pose or next(iter(prj.poses)), lo, hi, step, log=print)

    @srv.tool()
    def refcheck(project: str, poses: list[str] | None = None) -> dict:
        """購入品の公式の外形（Ref で結び付けた STEP など）が kenzu の形からはみ出さないか、印刷部品に食い込まないか"""
        from .ref import check
        prj = load(project)
        with quiet():
            return check(prj, poses, log=print)

    @srv.tool()
    def fem(project: str, parts: list[str] | None = None, h: float | None = None) -> str:
        """有限要素法で印刷部品の応力と安全率を見積もる（project.fem_cases が必要。gcc が必要。1 件に数十秒）。Markdown の表を返す"""
        from . import fem as _fem
        prj = load(project)
        with quiet():
            _, md = _fem.run(prj, parts or None, h, log=print)
        return md

    @srv.tool()
    def export_robot(project: str, verify: bool = True) -> dict:
        """URDF と MuJoCo の MJCF を out/urdf に書き出し、順運動学で kenzu の組立と一致するか確かめる（project.robot が必要）"""
        from .robot import export
        prj = load(project)
        out = path(project).parent / "out" / "urdf"
        with quiet() as log:
            rep = export(prj, out, verify=verify)
        return {"out": str(out), "problems": rep.get("problems", []), "files": sorted(str(p_.relative_to(out)) for p_ in out.rglob("*") if p_.suffix in (".urdf", ".xml")),
                "log": tail(log.getvalue(), 20)}

    @srv.tool()
    def report(project: str, max_chars: int = 30000) -> str:
        """前回の build のレポート（out/report.md）"""
        p = path(project).parent / "out" / "report.md"
        if not p.is_file():
            return "まだ build していません"
        t = p.read_text(encoding="utf-8")
        return t if len(t) <= max_chars else t[:max_chars] + f"\n…（残り {len(t) - max_chars} 文字は {p}）"

    return srv


def _brief(p):
    if "health" not in p:
        return p
    pr = p.get("print") or {}
    return {"kind": p["kind"], "mass_g": p["mass_g"], "bbox_mm": p["health"]["bbox_mm"], "ok": p["health"]["ok"],
            "print": {k: pr[k] for k in ("rotation_deg", "height_mm", "fits_bed") if k in pr} | (
                {"needs_support": pr["overhang"]["needs_support"], "bridges": pr["overhang"]["bridges"],
                 "thin_min_mm": (pr.get("thin_walls") or {}).get("min_mm")} if pr else {})}


def serve(root: Path):
    make_server(root).run("stdio")
