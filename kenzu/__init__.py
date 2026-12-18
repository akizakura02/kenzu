"""kenzu — Claude 向けのコードで書く CAD（build123d ベース）

部品をパラメータから作り、ビルドのたびに
  形状の健全性 / 印刷性（サポートの要否）/ 部品同士の干渉とすき間
を自動検査し、STEP・STL・確認用画像・レポート（JSON/Markdown）を出力する。
変わった部品だけを作り直すキャッシュ（kenzu.cache）、可動範囲の探索（kenzu.rom）、公式の外形との照合（kenzu.ref）、
有限要素法（kenzu.fem）、URDF/MJCF の書き出し（kenzu.robot）、AI エージェント向けの MCP サーバー（kenzu.mcp_server）を持つ。
"""
from .project import Project, MotionState, twist_insert_states
from .build import build, load_project
from .ref import Ref

__version__ = "0.2.0"
__all__ = ["Project", "MotionState", "twist_insert_states", "build", "load_project", "Ref", "__version__"]
