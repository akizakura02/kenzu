"""ボクセル有限要素法による、印刷部品の応力の見積もり（gcc が必要。C の解き方は voxfem.c）。

部品を同じ大きさの立方体に分け、外壁（PartDef.shell）は中身の詰まった材料、内側は充填率 infill の弱い材料
（剛性は充填率の 1.6 乗）とみなす。モーターの本体など、部品につながる金属の塊も一緒に入れられる。
印刷の上向き（print_rotation から計算）に対して「層をはがす引張」「層間のせん断」「最大の主応力」を分けて見て、
材料の強さとの比から安全率を出す。締結面のすぐ近く（剛体とみなした境界の誤差が大きい所）は除く。

    @project.fem_cases
    def fem(p):
        # 部品名 → (金属の塊を返す関数 or None, [(状況, 固定する節点, [(荷重の節点, 力 N, モーメント N·m, 作用点 mm), ...]), ...])
        # 節点を選ぶ関数は (節点の座標 (N,3), 金属の塊の節点か (N,)) → (N,) の真偽
        return {"bracket": (None, [("曲げ 10 N·m", lambda N, m: N[:, 2] < 1, [(lambda N, m: N[:, 2] > 39, (0, 0, 0), (10, 0, 0), (0, 0, 40))])])}

    project.fem_material = dict(E=3200, nu=0.35, s_layer=49, s_plane=115)   # MPa（既定は PAHT-CF の吸湿時）

  python -m kenzu fem <project.py> [部品名...] [--h 1.5]      # out/fem.md に書く
  python -m kenzu build ... --fem                             # 検査「強度（有限要素法）」として合否に入れる（安全率 project.fem_min_sf 以上で合格）
"""
from __future__ import annotations

import ctypes
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from ..assembly import Rx, Ry, Rz
from ..geom import to_mesh

HERE = Path(__file__).resolve().parent
MATERIAL = dict(E=3200.0, nu=0.35, s_layer=49.0, s_plane=115.0, shear=0.6, E_metal=25000.0)


def lib():
    """C の解き方をコンパイルして読む（ソースが変わったときだけコンパイルし直す）"""
    from ..cache import file_hash
    src = HERE / "voxfem.c"
    so = Path(tempfile.gettempdir()) / f"kenzu_voxfem_{file_hash(src)[:10]}.so"
    if not so.exists():
        cmd = ["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", "-o", str(so), str(src), "-lm"]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except FileNotFoundError:
            raise RuntimeError("有限要素法には C コンパイラ gcc が必要です")
    L = ctypes.CDLL(str(so))
    P = ctypes.POINTER
    L.solve.argtypes = [ctypes.c_int, ctypes.c_int, P(ctypes.c_int), P(ctypes.c_float), P(ctypes.c_ubyte), P(ctypes.c_double), P(ctypes.c_double), P(ctypes.c_double),
                        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, P(ctypes.c_double)]
    return L


class Vox:
    """部品（と、つながる金属の塊）を同じ格子の立方体に分ける"""

    def __init__(self, mesh, h, shell=2.0, infill=0.4, metal=(), E=3200.0, E_metal=25000.0):
        from scipy.ndimage import distance_transform_edt, label
        self.h = h
        lo = np.min([m.bounds[0] for m in (mesh, *metal)], axis=0)
        hi = np.max([m.bounds[1] for m in (mesh, *metal)], axis=0)
        self.n = n = np.ceil((hi - lo) / h).astype(int) + 2
        self.o = (lo + hi) / 2 - n * h / 2
        part = self.fill(mesh)
        lab, k = label(part)
        if k > 1:
            part = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        met = np.zeros(n, bool)
        for m in metal:
            met |= self.fill(m)
        met &= ~part
        occ = part | met
        lab, k = label(occ)
        if k > 1:
            occ = lab == lab[tuple(np.argwhere(part)[0])]
        dist = (distance_transform_edt(np.pad(part, 1))[1:-1, 1:-1, 1:-1] - 0.5) * h
        self.idx = np.argwhere(occ)
        self.cen = self.o + (self.idx + 0.5) * h
        self.is_part = part[occ]
        solid = shell is None or infill is None or infill >= 0.99
        self.shell = self.is_part & (dist[occ] < (1e9 if solid else shell))
        inf = 1.0 if solid else infill
        self.E = np.where(self.is_part, np.where(self.shell, E, E * inf ** 1.6), E_metal).astype(np.float32)
        C = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
        g = self.idx[:, None, :] + C[None]
        fl = np.ravel_multi_index(g.reshape(-1, 3).T, n + 1)
        uq, inv = np.unique(fl, return_inverse=True)
        self.conn = inv.reshape(-1, 8).astype(np.int32)
        self.nodes = self.o + np.array(np.unravel_index(uq, n + 1)).T * h
        m_ = np.zeros(len(uq), bool)
        m_[self.conn[~self.is_part].ravel()] = True
        self.metal_node = m_

    def fill(self, mesh):
        """z 方向の光線で塗りつぶす"""
        n, h = self.n, self.h
        xs, ys = (self.o[0] + (np.arange(n[0]) + 0.5) * h + 1.3e-4), (self.o[1] + (np.arange(n[1]) + 0.5) * h + 0.7e-4)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        O = np.c_[X.ravel(), Y.ravel(), np.full(X.size, mesh.bounds[0][2] - 5)]
        loc, ir, _ = mesh.ray.intersects_location(O, np.tile([0, 0, 1.0], (len(O), 1)), multiple_hits=True)
        occ = np.zeros(n, bool)
        zc = self.o[2] + (np.arange(n[2]) + 0.5) * h
        order = np.lexsort((loc[:, 2], ir))
        ir, z = ir[order], loc[order, 2]
        st = np.flatnonzero(np.r_[True, np.diff(ir) > 0])
        for a, b in zip(st, np.r_[st[1:], len(ir)]):
            q = z[a:b]
            q = q[np.r_[True, np.diff(q) > 1e-4]]
            if len(q) % 2:
                continue
            i, j = divmod(ir[a], n[1])
            for z0, z1 in zip(q[::2], q[1::2]):
                occ[i, j, (zc > z0) & (zc < z1)] = True
        return occ


def rigid_load(X, F, M, at):
    """節点 X に、点 at まわりの力 F [N]・モーメント M [N·m] と釣り合う力を配る（剛体の板で押すのと同じ配り方）"""
    r = X - X.mean(0)
    F = np.asarray(F, float)
    M = np.asarray(M, float) * 1000.0 + np.cross(np.asarray(at, float) - X.mean(0), F)
    J = (r ** 2).sum() * np.eye(3) - r.T @ r
    return F / len(X) + np.cross(np.linalg.solve(J, M), r)


def solve_part(mesh, cases, h=1.5, shell=2.0, infill=0.4, metal=(), up=(0, 0, 1), material=None, name="", log=None, keep_fields=False):
    """1 つの部品の荷重の場合ごとに解く。戻り値は場合ごとの辞書のリスト"""
    from scipy.spatial import cKDTree
    mat = {**MATERIAL, **(material or {})}
    v = Vox(mesh, h, shell, infill, list(metal), E=mat["E"], E_metal=mat["E_metal"])
    up = np.asarray(up, float) / np.linalg.norm(up)
    L = lib()
    pt = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
    N, nn, ne, mn = v.nodes, len(v.nodes), len(v.conn), v.metal_node
    touch = np.zeros(nn, bool)                                         # 部品と金属の境目
    touch[v.conn[v.is_part].ravel()] = True
    touch &= mn
    out = []
    for label, fx, loads in cases:
        fs = np.asarray(fx(N, mn), bool)
        f, near = np.zeros((nn, 3)), fs | touch
        for sel, F, M, at in loads:
            q = np.asarray(sel(N, mn), bool)
            if q.sum() < 8 or fs.sum() < 8:
                raise RuntimeError(f"{name} {label}: 選んだ節点が少なすぎる（荷重 {q.sum()}、固定 {fs.sum()}）。選ぶ範囲かボクセルの大きさ h を見直す")
            f[q] += rigid_load(N[q], F, M, at)
            if np.asarray(sel(N, np.zeros(nn, bool)), bool).any():
                near |= q & ~mn
        fix = np.ascontiguousarray(np.repeat(fs[:, None], 3, 1).astype(np.uint8))
        u, sig, res = np.zeros((nn, 3)), np.zeros((ne, 6)), ctypes.c_double()
        t = time.time()
        conn, f = np.ascontiguousarray(v.conn), np.ascontiguousarray(f)
        it = L.solve(nn, ne, pt(conn, ctypes.c_int), pt(v.E, ctypes.c_float), pt(fix, ctypes.c_ubyte), pt(f, ctypes.c_double), pt(u, ctypes.c_double), pt(sig, ctypes.c_double),
                     h, mat["nu"], 5e-5, 20000, ctypes.byref(res))
        S = np.zeros((ne, 3, 3))
        for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
            S[:, i, j] = S[:, j, i] = sig[:, k]
        use = v.shell & (cKDTree(N[near]).query(v.cen)[0] > 4.0)
        if use.sum() < 20:
            use = v.is_part.copy()
        sn = np.einsum("i,eij,j->e", up, S, up)                          # 層に垂直な引張
        tv = np.linalg.norm(np.einsum("eij,j->ei", S, up) - sn[:, None] * up, axis=1)      # 層どうしのせん断
        s1 = np.linalg.eigvalsh(S)[:, 2]
        q = lambda a: float(np.percentile(a[use], 99.95))
        ratio = np.maximum.reduce([sn / mat["s_layer"], s1 / mat["s_plane"], tv / (mat["shear"] * mat["s_layer"])])
        rq = float(np.percentile(ratio[use], 99.95))
        w = v.cen[use][np.argmax(np.where(ratio[use] <= rq, ratio[use], -1e9))]
        r = dict(part=name, case=label, layer=q(sn), shear=q(tv), principal=q(s1), sf=1 / max(rq, 1e-9),
                 disp=float(np.linalg.norm(u[~mn | touch], axis=1).max()), at=w.round(1).tolist(), it=int(it), res=float(res.value), elements=int(ne), sec=round(time.time() - t, 1),
                 converged=bool(res.value < 1e-4))
        if keep_fields:
            r["fields"] = dict(cen=v.cen, ratio=np.where(use, ratio, 0), u=u, nodes=N, conn=v.conn, part=v.is_part)
        out.append(r)
        if log:
            log(f"  {name:16s} {label:30s} 層はがし {r['layer']:5.1f}  層間せん断 {r['shear']:5.1f}  主応力 {r['principal']:5.1f} MPa  "
                f"安全率 {r['sf']:4.1f}  たわみ {r['disp']:.2f} mm（要素 {ne}、{r['sec']:.0f} 秒）")
    return out


def run(prj, parts=None, h=None, log=print, cache=None):
    """project.fem_cases の部品を解く。戻り値: (結果のリスト, Markdown)"""
    from ..build import make_shapes
    from ..cache import dep_files, file_hash, h as hh, kenzu_hash
    if prj.fem_fn is None:
        return [], ""
    h = h or prj.fem_h
    C = prj.fem_fn(prj.p)
    names = [n for n in C if not parts or n in parts]
    unknown = [n for n in (parts or []) if n not in C]
    if unknown:
        raise SystemExit(f"荷重の場合が定義されていない部品: {', '.join(unknown)}（候補: {', '.join(C)}）")
    shapes, keys, cache = make_shapes(prj, cache, set(names))
    files = dep_files(prj.fem_fn, prj.root) if prj.root else []
    common = hh([file_hash(f) for f in files], sorted(prj.p.as_dict().items(), key=lambda kv: kv[0]), prj.fem_material, h, kenzu_hash("fem/__init__") if (HERE / "__init__.py").exists() else "", file_hash(HERE / "voxfem.c"))
    R = []
    for n in names:
        d = prj.parts[n]
        k = hh("fem", keys[n], common)
        got = cache.get_obj(k)
        if got is None:
            metal_fn, cases = C[n]
            mesh = to_mesh(shapes[n], tol=0.05, ang=0.2)
            metal = [to_mesh(q, tol=0.1, ang=0.25) for q in (metal_fn() if metal_fn else [])]
            rx, ry, rz = d.print_rotation
            up = (Rz(rz) @ Ry(ry) @ Rx(rx))[:3, :3].T @ np.array([0, 0, 1.0])      # 印刷の上向き（部品の座標）
            got = solve_part(mesh, cases, h, d.shell if d.shell is not None else 2.0, d.infill if d.infill is not None else 1.0, metal, up, prj.fem_material, n, log)
            cache.put_obj(k, got)
        elif log:
            for r in got:
                log(f"  {n:16s} {r['case']:30s} 安全率 {r['sf']:4.1f}（前回の結果）")
        R += got
    cache.save()
    return R, report(R, h, prj)


def report(R, h, prj):
    if not R:
        return ""
    mat = {**MATERIAL, **(prj.fem_material or {})}
    lo = min(R, key=lambda r: r["sf"])
    L = ["# 有限要素法による応力の見積もり", "",
         f"ボクセル {h} mm。安全率は材料の強さ（層間 {mat['s_layer']:g} MPa、面内 {mat['s_plane']:g} MPa、層間せん断はその {mat['shear']:g} 倍）に対する値。"
         "外壁は中身の詰まった材料、内側は充填率の弱い材料とみなしています。", "",
         "| 部品 | 荷重 | 層をはがす引張 MPa | 層間せん断 MPa | 最大主応力 MPa | 安全率 | たわみ mm | 収束 |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['part']} | {r['case']} | {r['layer']:.1f} | {r['shear']:.1f} | {r['principal']:.1f} | {r['sf']:.1f} | {r['disp']:.2f} | {'✓' if r.get('converged', True) else '✗'} |" for r in R]
    L += ["", f"いちばん小さい安全率は {lo['sf']:.1f}（{lo['part']}、{lo['case']}、部品の座標 {tuple(lo['at'])} 付近）。"
          "締結面から 4 mm 以内は境界条件の誤差が大きいので除き、上位 0.05% の点（角の数値的な特異点）も除いています。", ""]
    return "\n".join(L)
