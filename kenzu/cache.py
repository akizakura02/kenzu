"""作り直しを速くするキャッシュ（プロジェクトのフォルダの .kenzu_cache/）。

部品ごとに「形のキー」を決め、キーが同じなら前回の形・検査結果・出力ファイルを使い回す。
形のキーは次から作る（どれかが変われば作り直す）:
  - 部品の関数が書かれたファイルと、そこから import しているプロジェクト内のファイルの中身
  - 前回の実行で部品の関数が読んだパラメータの値（読まなかったパラメータを変えても作り直さない）
  - build123d の版、部品の `deps` に書いたファイル（参照データなど）の中身
姿勢の干渉は「部品の組 × 相対位置」ごとに覚えるので、1 つの部品を直すと、その部品が関わる組だけを調べ直す。

  python -m kenzu build ... --no-cache     # キャッシュを使わない
  python -m kenzu clean <project.py>       # キャッシュを消す
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import json
import pickle
import shutil
import sys
import threading
from pathlib import Path

import numpy as np

CACHE_VERSION = "1"
_rec = threading.local()


# ------------------------------------------------------------ パラメータの読み取りを記録する
@contextlib.contextmanager
def record_params():
    """with の中で読まれたパラメータの名前を集める（入れ子にもできる）"""
    stack = getattr(_rec, "stack", None)
    if stack is None:
        stack = _rec.stack = []
    s = set()
    stack.append(s)
    try:
        yield s
    finally:
        stack.pop()
        if stack:
            stack[-1] |= s


def note_param(name):
    for s in getattr(_rec, "stack", ()) or ():
        s.add(name)


# ------------------------------------------------------------ ハッシュ
def h(*parts) -> str:
    m = hashlib.sha256()
    for x in parts:
        if isinstance(x, (bytes, bytearray)):
            m.update(x)
        elif isinstance(x, np.ndarray):
            m.update(np.ascontiguousarray(x).tobytes())
        else:
            m.update(repr(x).encode())
        m.update(b"\x00")
    return m.hexdigest()[:24]


_file_hash: dict = {}


def file_hash(path) -> str:
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return "missing"
    k = (str(path), st.st_mtime_ns, st.st_size)
    if k not in _file_hash:
        _file_hash[k] = h(path.read_bytes())
    return _file_hash[k]


_kenzu_hash: dict = {}


def kenzu_hash(*names) -> str:
    """kenzu 自身のファイルの中身（names を省くと全部）"""
    key = names or ("*",)
    if key not in _kenzu_hash:
        root = Path(__file__).parent
        files = sorted(root.glob("*.py")) if not names else [root / f"{n}.py" for n in names]
        _kenzu_hash[key] = h(CACHE_VERSION, *[file_hash(f) for f in files])
    return _kenzu_hash[key]


# ------------------------------------------------------------ 依存ファイル（静的な import の木）
def _imports(path: Path, root: Path) -> set:
    """path の中の import 文が指す、root の下の .py ファイル"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    out = set()
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [(a.name, 0) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names = [(base, node.level)] + [((base + "." if base else "") + a.name, node.level) for a in node.names]
        for mod, level in names:
            if level:
                d = path.parent
                for _ in range(level - 1):
                    d = d.parent
                cands = [d / Path(*mod.split(".")) if mod else d]
            else:
                cands = [root / Path(*mod.split("."))]
            for c in cands:
                for f in (c.with_suffix(".py"), c / "__init__.py"):
                    if f.is_file():
                        out.add(f.resolve())
    return out


def dep_files(fn, root: Path) -> list:
    """関数 fn が依存するプロジェクト内のファイル（fn の書かれたファイルから import をたどる）"""
    root = Path(root).resolve()
    start = set()
    funcs = [fn]
    while funcs:                                       # クロージャの中の関数もたどる（mirrored など）
        f = funcs.pop()
        try:
            src = Path(inspect.getsourcefile(f)).resolve()
        except (TypeError, OSError):
            continue
        start.add(src)
        for c in (getattr(f, "__closure__", None) or ()):
            v = c.cell_contents
            if callable(v) and hasattr(v, "__code__"):
                funcs.append(v)
            elif hasattr(v, "fn") and callable(v.fn):
                funcs.append(v.fn)
        for v in (getattr(f, "__defaults__", None) or ()):
            if hasattr(v, "fn") and callable(v.fn):
                funcs.append(v.fn)
    seen, todo = set(), [s for s in start if root in s.parents]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        todo += [g for g in _imports(f, root) if g not in seen]
    # プロジェクトの外（kenzu 自身など）は、kenzu のハッシュでまとめて扱う
    return sorted(seen | {s for s in start if root not in s.parents and "kenzu" not in s.parts[-2:]})


# ------------------------------------------------------------ キャッシュ本体
class Cache:
    def __init__(self, root: Path, enabled=True):
        self.root = Path(root)
        self.enabled = enabled
        self.dir = self.root / ".kenzu_cache"
        self.man = {}
        self.pairs = {}
        self.hits = {"part": 0, "part_miss": 0, "pair": 0, "pair_miss": 0, "file": 0}
        if enabled:
            (self.dir / "obj").mkdir(parents=True, exist_ok=True)
            try:
                self.man = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
            except Exception:
                self.man = {}
            try:
                with open(self.dir / "pairs.pkl", "rb") as f:
                    self.pairs = pickle.load(f)
            except Exception:
                self.pairs = {}
        self._pairs_n = len(self.pairs)

    # ---- 部品の形のキー ----
    def shape_key(self, prj, name, d):
        """記録してあるパラメータの読み取りから、今のキーを作る。初めての部品は None"""
        files = dep_files(d.fn, self.root)
        fh = h(*[(str(f.relative_to(self.root)) if self.root in f.parents else f.name, file_hash(f)) for f in files],
               *[file_hash(self.root / x) for x in d.deps], kenzu_hash("project", "geom"), _b123d())
        ent = self.man.get("parts", {}).get(name)
        if not ent or ent.get("files") != fh:
            return None, fh
        vals = []
        for k in ent["params"]:
            try:
                vals.append((k, getattr(prj.p, k)))
            except AttributeError:
                return None, fh
        return h(name, getattr(d.fn, "__qualname__", ""), fh, vals, d.mirror_of), fh

    def remember_shape(self, prj, name, d, fh, params):
        ps = sorted(params)
        key = h(name, getattr(d.fn, "__qualname__", ""), fh, [(k, getattr(prj.p, k)) for k in ps], d.mirror_of)
        self.man.setdefault("parts", {})[name] = {"files": fh, "params": ps, "key": key}
        return key

    # ---- 物の出し入れ ----
    def _p(self, key, ext):
        return self.dir / "obj" / f"{key}.{ext}"

    def get_obj(self, key):
        if not self.enabled:
            return None
        p = self._p(key, "pkl")
        if p.exists():
            try:
                with open(p, "rb") as f:
                    return pickle.load(f)
            except Exception:
                return None
        return None

    def put_obj(self, key, obj):
        if self.enabled:
            with open(self._p(key, "pkl"), "wb") as f:
                pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    def get_shape(self, key):
        if not self.enabled:
            return None
        p = self._p(key, "brep")
        if not p.exists():
            return None
        try:
            from OCP.BRep import BRep_Builder
            from OCP.BRepTools import BRepTools
            from OCP.TopoDS import TopoDS_Shape
            from build123d import Shape
            s = TopoDS_Shape()
            if not BRepTools.Read_s(s, str(p), BRep_Builder()):
                return None
            return Shape.cast(s) if hasattr(Shape, "cast") else Shape(s)
        except Exception:
            return None

    def put_shape(self, key, shape):
        """形をしまい、しまったものを読み直して返す（作った直後でも、次に読んだときと同じ形で検査するため。
        BRep に書いて読むと面の順番などがわずかに変わり、三角形に分けた結果が少し違うことがある）"""
        if not self.enabled:
            return shape
        try:
            from OCP.BRepTools import BRepTools
            BRepTools.Write_s(shape.wrapped, str(self._p(key, "brep")))
        except Exception:
            return shape
        return self.get_shape(key) or shape

    def restore_file(self, key, tag, dest) -> bool:
        """キャッシュにあるファイルを dest へ（同じ中身ならそのまま）"""
        if not self.enabled:
            return False
        src = self.dir / "obj" / f"{key}.{tag}"
        if not src.exists():
            return False
        dest = Path(dest)
        if not (dest.exists() and dest.stat().st_size == src.stat().st_size and file_hash(dest) == file_hash(src)):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        self.hits["file"] += 1
        return True

    def store_file(self, key, tag, src):
        if self.enabled and Path(src).exists():
            shutil.copyfile(src, self.dir / "obj" / f"{key}.{tag}")

    # ---- 干渉の組 ----
    def pair_key(self, ka, kb, Ma, Mb, tol):
        R = np.linalg.inv(Ma) @ Mb
        if ka > kb:
            ka, kb, R = kb, ka, np.linalg.inv(R)
        return h(ka, kb, np.round(R, 5) + 0.0, tol)

    def save(self):
        if not self.enabled:
            return
        (self.dir / "manifest.json").write_text(json.dumps(self.man, ensure_ascii=False), encoding="utf-8")
        if len(self.pairs) != self._pairs_n:
            if len(self.pairs) > 400000:                 # 大きくなりすぎたら古いものを捨てる
                self.pairs = dict(list(self.pairs.items())[-200000:])
            with open(self.dir / "pairs.pkl", "wb") as f:
                pickle.dump(self.pairs, f, protocol=pickle.HIGHEST_PROTOCOL)

    def summary(self):
        x = self.hits
        return (f"キャッシュ: 部品 {x['part']} 個を再利用・{x['part_miss']} 個を作成、"
                f"干渉の組 {x['pair']} を再利用・{x['pair_miss']} を計算")


def _b123d():
    m = sys.modules.get("build123d")
    return getattr(m, "__version__", "?")


def clean(root):
    """キャッシュを消す。戻り値は消した大きさ（バイト）"""
    d = Path(root) / ".kenzu_cache"
    n = 0
    if d.exists():
        n = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        shutil.rmtree(d)
    return n
