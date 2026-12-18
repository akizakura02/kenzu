"""追加の書き出し（プラグイン）。

kenzu が標準で書くのは STEP・STL・画像・レポート。ほかの形式（自作のビューアー用のシーン、3MF など）は、
書き出しのプラグインとして足せる。プラグインは次のどちらかで登録する。

1. パッケージの entry point（インストールしたすべてのプロジェクトで使われる）
       [project.entry-points."kenzu.exporters"]
       myviewer = "my_package:MyExporter"
2. project.py で  project.exporters.append(MyExporter())

プラグインは name（出力フォルダの名前にもなる）と、次のメソッドのうち使うものを持つ。
どれも書いたファイルのパスのリストを返す。kenzu は入力（部品の形・配置）とプラグインのソースから
キーを作り、変わっていなければ前回のファイルを戻して呼び出しを省く。

    def print_layout(self, prj, out, parts):
        # parts: [(部品名, 印刷の向きに回した形 (build123d), 色 "#rrggbb")]
    def assembly(self, prj, out, name, insts, shapes):
        # 姿勢（最初の姿勢）か prj.assemblies の組立。insts: [Inst(名前, 部品名, 4×4 行列)]、shapes: {部品名: 形}

out はこのプラグイン用のフォルダ（<出力先>/<name>）。例外は記録して先へ進む（ビルドは失敗させない）。
"""
from __future__ import annotations

import inspect
from pathlib import Path

from .cache import file_hash


def discover(prj, enabled=True):
    """使うプラグインのリスト（entry point のもの + project.exporters）"""
    if not enabled:
        return []
    found = []
    try:
        from importlib.metadata import entry_points
        for ep in entry_points(group="kenzu.exporters"):
            try:
                obj = ep.load()
                found.append(obj() if inspect.isclass(obj) else obj)
            except Exception as e:                                  # 壊れたプラグインでビルドを止めない
                print(f"  書き出しのプラグイン {ep.name} を読めません: {type(e).__name__}: {e}")
    except Exception:
        pass
    found += list(getattr(prj, "exporters", []))
    seen, out = set(), []
    for x in found:
        n = getattr(x, "name", type(x).__name__)
        if n not in seen:
            seen.add(n)
            out.append(x)
    return out


def version(x):
    """プラグインのソースのハッシュ（直したら作り直す）"""
    try:
        return file_hash(Path(inspect.getsourcefile(type(x))))
    except (TypeError, OSError):
        return getattr(x, "version", "")


def run(cache, key, out_dir, fn, log, label):
    """キャッシュにあれば戻し、無ければ fn() を呼んで書いたファイルをしまう"""
    out_dir = Path(out_dir)
    got = cache.get_obj(key)
    if got is not None and all(cache.restore_file(key, f"x{i}", out_dir / rel) for i, rel in enumerate(got)):
        return
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = [Path(p) for p in (fn() or [])]
    except Exception as e:
        log(f"  {label} を省略: {type(e).__name__}: {e}")
        return
    rels = []
    for i, p in enumerate(paths):
        try:
            rel = p.resolve().relative_to(out_dir.resolve())
        except ValueError:
            continue
        cache.store_file(key, f"x{len(rels)}", p)
        rels.append(str(rel))
    cache.put_obj(key, rels)
