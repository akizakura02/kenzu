"""ビルド：部品を作り、検査し、STEP/STL/画像/レポートを書き出す。"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from build123d import Compound, CenterOf, export_step, export_stl

from .assembly import CollisionWorld, Inst, apply, mass_properties, to_location
from .checks import interference, overhang_analysis, solid_health, thin_walls
from .geom import as_shape, print_oriented, section_vertical, to_mesh
from .project import Project, part_mass_g
from .cache import Cache, kenzu_hash, h as hc, record_params
from . import render


def _log_part(log, name, d, pr):
    if d.kind == "printed" and "health" in pr:
        ok = pr["health"]["ok"] and pr.get("print", {}).get("overhang", {}).get("ok", True)
        log(f"{'✓' if ok else '!'} 部品 {name}: {pr['mass_g']} g, 外形 {pr['health']['bbox_mm']}"
            + (f", 要サポート {pr['print']['overhang']['needs_support']} / ブリッジ {pr['print']['overhang']['bridges']}" if d.printable else ""))


def _coll_mesh(cache, key, shape):
    """干渉検査用のメッシュ（形のキーごとにキャッシュ）"""
    import trimesh
    ck = hc("coll", key, kenzu_hash("geom")) if key else None
    ent = cache.get_obj(ck) if (cache is not None and ck) else None
    if ent is not None:
        return trimesh.Trimesh(ent[0], ent[1], process=False)
    m = to_mesh(shape, tol=0.05, ang=0.2)
    if cache is not None and ck:
        cache.put_obj(ck, (np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)))
    return m


_ROOTS: set = set()                                            # これまでに読んだプロジェクトのフォルダ


def load_project(path) -> Project:
    """project.py を読む。プロジェクトのフォルダの中のモジュール（hum/ など）に分けて書いてもよい。
    同じプロセスで読み直すと、そのフォルダのモジュールも読み直す（別のプロジェクトと名前が重なっても混ざらない）。"""
    path = Path(path).resolve()
    root = path.parent
    _ROOTS.add(root)
    for k, m in list(sys.modules.items()):                     # 前に読んだプロジェクトのモジュールを捨てる（このフォルダも、別のフォルダも）
        f = getattr(m, "__file__", None)
        if f and not k.startswith("kenzu") and any(r in Path(f).resolve().parents for r in _ROOTS):
            del sys.modules[k]
    for r in _ROOTS:                                           # 前のプロジェクトのフォルダは import の検索先から外す
        while str(r) in sys.path:
            sys.path.remove(str(r))
    sys.path.insert(0, str(root))                              # 部品の関数の中で import しても見つかるよう、残しておく
    spec = importlib.util.spec_from_file_location(path.stem + "_kenzu", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prj = getattr(mod, "project", None)
    if not isinstance(prj, Project):
        raise SystemExit(f"{path} に `project = Project(...)` がありません")
    prj.root, prj.source = root, path
    return prj


def make_shapes(prj, cache=None, names=None):
    """部品の形を作る（キャッシュがあれば読む）。戻り値: (形の辞書, 形のキーの辞書, キャッシュ)。最後に cache.save() を呼ぶこと"""
    if cache is None:
        cache = Cache(prj.root, enabled=prj.root is not None)
    shapes, keys = {}, {}
    for n, d in prj.parts.items():
        if names is not None and n not in names:
            continue
        k, fh = cache.shape_key(prj, n, d)
        s = cache.get_shape(k) if k else None
        if s is None:
            with record_params() as used:
                s = as_shape(d.fn(prj.p))
            k = cache.remember_shape(prj, n, d, fh, used)
            s = cache.put_shape(k, s)
        shapes[n], keys[n] = s, k
    return shapes, keys, cache


class Context:
    """独自検査に渡す情報。"""

    def __init__(self, prj, shapes, mass, centroid, cache=None, keys=None):
        self.cache, self.keys = cache, keys or {}
        self._world = None
        self.p = prj.p
        self.project = prj
        self.shapes = shapes
        self.part_mass = mass
        self.part_centroid = centroid

    def layout(self, pose_name_or_dict):
        pose = self.project.poses[pose_name_or_dict] if isinstance(pose_name_or_dict, str) else pose_name_or_dict
        return self.project.layout_fn(self.p, pose)

    def mass_properties(self, insts):
        return mass_properties(insts, self.part_mass, self.part_centroid)

    def collisions(self, insts, ignore=None, tol_mm3=1.0):
        """独自の検査から使う干渉検査（ビルドと同じメッシュとキャッシュを使う）。戻り値は重なった組のリスト"""
        if self._world is None:
            self._world = CollisionWorld({n: _coll_mesh(self.cache, self.keys.get(n), s) for n, s in self.shapes.items()})
        insts = [i for i in insts if i.part in self.shapes and self.project.parts[i.part].kind != "mass"]
        c = self.cache if self.cache is not None and self.cache.enabled else None
        hits, _ = self._world.check(insts, ignore=self.project.pose_ignore if ignore is None else ignore, tol_mm3=tol_mm3, cache=c, keys=self.keys)
        return hits


def export_assembly(prj, insts, shapes, path, label):
    """組立の STEP。同じ部品は形を 1 回だけ書いて使い回す（ファイルが小さくなる）。名前は部品名、色つき"""
    from build123d import Color, Plane, mirror
    children, flipped = [], {}
    for i in insts:
        if prj.parts[i.part].kind in ("zone", "mass"):
            continue
        loc, mir = to_location(i.M)
        s = shapes[i.part]
        if mir:
            if i.part not in flipped:
                flipped[i.part] = mirror(s, Plane.XZ)
            s = flipped[i.part]
        s = s.moved(loc)
        s.label, s.color = i.part, Color(prj.parts[i.part].color)
        children.append(s)
    export_step(Compound(children=children, label=label), str(path), write_pcurves=False)


def _loc_matrix(loc):
    """build123d の Location → 4×4 行列"""
    t = loc.wrapped.Transformation()
    M = np.eye(4)
    for i in range(3):
        for j in range(4):
            M[i, j] = t.Value(i + 1, j + 1)
    return M


def build(prj: Project, out: Path, overrides=None, images=True, motions=True, only_parts=None, log=print, use_cache=True, fem=False, refs=True,
          exporters=True) -> dict:
    """部品を作って検査し、出力する。use_cache=False でキャッシュを使わない（kenzu.cache を参照）。
    fem=True で project.fem_cases の有限要素法も検査に入れる。refs=False で公式の外形との照合を省く。
    exporters=False で書き出しのプラグイン（kenzu.exporters を参照）を使わない"""
    out = Path(out)
    cache = Cache(prj.root, enabled=use_cache and prj.root is not None)
    from . import exporters as _ex
    plugins = _ex.discover(prj, exporters)
    for d in ("step", "stl", "img"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for k, v in (overrides or {}).items():
        prj.p.set(k, v)

    t0 = time.time()
    rep = {"project": prj.name, "title": prj.title, "params": [], "parts": {}, "motions": [], "poses": [],
           "assemblies": [], "checks": [], "mass": None, "notes": prj.notes, "ok": True, "problems": []}
    rep["params"] = [dict(name=x.name, value=x.value, unit=x.unit, desc=x.desc, group=x.group) for x in prj.p.items()]

    # ---- 部品 ----
    shapes, print_meshes, part_mass, part_centroid = {}, [], {}, {}
    keys, ckeys = {}, {}                                              # 部品名 → 形のキー / 検査のキー
    for name, d in prj.parts.items():
        if only_parts and name not in only_parts and d.kind == "printed":
            continue
        # 形（キャッシュにあれば読む）
        k_shape, fh = cache.shape_key(prj, name, d)
        shp = cache.get_shape(k_shape) if k_shape else None
        if shp is None:
            try:
                with record_params() as used:
                    shp = as_shape(d.fn(prj.p))
            except Exception as e:
                rep["parts"][name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                rep["problems"].append(f"部品 {name} の生成に失敗: {e}")
                log(f"✗ {name}: 生成失敗 {type(e).__name__}: {e}")
                continue
            k_shape = cache.remember_shape(prj, name, d, fh, used)
            shp = cache.put_shape(k_shape, shp)
        shapes[name], keys[name] = shp, k_shape
        # 検査の結果（形と、検査の設定・kenzu の版が同じなら使い回す）
        ck = hc(k_shape, kenzu_hash("checks", "geom", "build", "project"), prj.printer, getattr(prj, "min_wall_mm", 0.8), prj.bed, prj.bed_margin,
                d.print_rotation, d.printable, d.kind, d.mass_g, d.density, d.fill, d.shell, d.infill, d.material, d.qty, d.color, d.desc, d.mirror_of)
        ckeys[name] = ck
        ent = cache.get_obj(ck)
        want_img = images and d.printable
        if ent is not None and (not want_img or cache.restore_file(ck, "png", out / "img" / f"part_{name}.png")) \
                and (d.kind != "printed" or cache.restore_file(ck, "step", out / "step" / f"{name}.step")) \
                and (not d.printable or cache.restore_file(ck, "stl", out / "stl" / f"{name}.stl")):
            cache.hits["part"] += 1
            pr, part_mass[name], part_centroid[name] = ent["pr"], ent["mass"], np.asarray(ent["centroid"])
            rep["problems"] += ent["problems"]
            rep["parts"][name] = pr
            if d.printable:
                print_meshes.append((name, None, d.color))
            _log_part(log, name, d, pr)
            continue
        cache.hits["part_miss"] += 1
        probs = []
        vol = float(shp.volume)
        try:
            c = shp.center(CenterOf.MASS)
            part_centroid[name] = np.array([c.X, c.Y, c.Z])
        except Exception:
            bb = shp.bounding_box()
            part_centroid[name] = np.array([(bb.min.X + bb.max.X) / 2, (bb.min.Y + bb.max.Y) / 2, (bb.min.Z + bb.max.Z) / 2])
        part_mass[name] = part_mass_g(d, shp)
        pr = {"desc": d.desc, "kind": d.kind, "printable": d.printable, "color": d.color, "qty": d.qty,
              "material": d.material if d.kind == "printed" else "", "mass_g": round(part_mass[name], 1),
              "mirror_of": d.mirror_of}
        if d.kind == "printed":
            export_step(shp, str(out / "step" / f"{name}.step"))
            cache.store_file(ck, "step", out / "step" / f"{name}.step")
            mesh_design = to_mesh(shp)
            pr["health"] = solid_health(shp, mesh_design)
            if not pr["health"]["ok"]:
                probs.append(f"部品 {name} の形状が不正（valid={pr['health']['brep_valid']}, 水密={pr['health']['watertight']}, 立体数={pr['health']['solids']}）")
        else:
            bb = shp.bounding_box()
            pr["health"] = {"ok": True, "volume_mm3": round(vol, 1), "bbox_mm": [round(bb.size.X, 1), round(bb.size.Y, 1), round(bb.size.Z, 1)]}
        if d.printable:
            ps = print_oriented(shp, d.print_rotation)
            export_stl(ps, str(out / "stl" / f"{name}.stl"), tolerance=0.01, angular_tolerance=0.1)
            cache.store_file(ck, "stl", out / "stl" / f"{name}.stl")
            pm = to_mesh(ps)
            oh = overhang_analysis(pm, **prj.printer)
            ext = (pm.bounds[1] - pm.bounds[0])
            pr["print"] = {"rotation_deg": list(d.print_rotation), "height_mm": round(float(ext[2]), 2),
                           "footprint_mm": [round(float(x), 2) for x in ext[:2]],
                           "overhang": {k: v for k, v in oh.items() if k != "regions"},
                           "overhang_regions": [{k: v for k, v in r.items() if k != "faces"} for r in oh["regions"]]}
            if prj.bed:
                bx, by, bz = prj.bed
                fx, fy = sorted(ext[:2])
                mg = getattr(prj, "bed_margin", 4.0)
                fits = (fx <= min(bx, by) - mg and fy <= max(bx, by) - mg and ext[2] <= bz)
                pr["print"]["fits_bed"] = bool(fits)
                if not fits:
                    probs.append(f"部品 {name}: ベッド {bx}×{by}×{bz} に収まらない（{ext[0]:.0f}×{ext[1]:.0f}×{ext[2]:.0f}）")
            if not oh["ok"]:
                probs.append(f"部品 {name}: サポートが必要な張り出しが {oh['needs_support']} か所")
            tw = thin_walls(pm, limit_mm=getattr(prj, "min_wall_mm", 0.8))
            pr["print"]["thin_walls"] = tw
            if not tw["ok"]:
                sp = tw["spots"][0]
                probs.append(f"部品 {name}: {tw['limit_mm']} mm 未満の薄い壁が {len(tw['spots'])} か所"
                             f"（例: {tuple(sp['at_mm'])} 付近 {sp['min_mm']} mm）")
            print_meshes.append((name, pm, d.color))
            if images:
                render.part_sheet(out / "img" / f"part_{name}.png", name, pm, d.color, oh, title=f"{name} — {d.desc}")
                cache.store_file(ck, "png", out / "img" / f"part_{name}.png")
        rep["parts"][name] = pr
        rep["problems"] += probs
        cache.put_obj(ck, {"pr": pr, "mass": part_mass[name], "centroid": part_centroid[name].tolist(), "problems": probs})
        _log_part(log, name, d, pr)

    if print_meshes:
        for x in plugins:
            if hasattr(x, "print_layout"):
                lk = hc("x_print_layout", x.name, _ex.version(x), [ckeys[n] for n, _, _ in print_meshes])
                _ex.run(cache, lk, out / x.name, lambda x=x: x.print_layout(prj, out / x.name, [(n, print_oriented(shapes[n], prj.parts[n].print_rotation), c) for n, _, c in print_meshes]),
                        log, f"{x.name} の印刷の並び")

    # ---- 動き（1 部品が動く単純な干渉検査）----
    for mo in (prj.motions if motions else []):
        if mo.moving not in shapes or any(f not in shapes for f in mo.fixed):
            continue
        fixed = shapes[mo.fixed[0]] if len(mo.fixed) == 1 else Compound(children=[shapes[f] for f in mo.fixed])
        mr = {"name": mo.name, "desc": mo.desc, "moving": mo.moving, "fixed": mo.fixed, "states": [], "ok": True}
        frames = []
        fmesh = to_mesh(fixed) if images else None
        for st in mo.states:
            mv = shapes[mo.moving].moved(st.location)
            r = interference(mv, fixed)
            r["label"] = st.label
            mr["states"].append(r)
            if not r["ok"]:
                mr["ok"] = False
            if images:
                mm = to_mesh(mv)
                g_mv = section_vertical(mm, st.section_angle)
                g_fx = section_vertical(fmesh, st.section_angle)
                frames.append({"label": st.label, "ok": r["ok"],
                               "polys": [(g_fx, prj.parts[mo.fixed[0]].color), (g_mv, prj.parts[mo.moving].color)],
                               "overlap": g_mv.intersection(g_fx)})
        if not mr["ok"]:
            bad = [s["label"] for s in mr["states"] if not s["ok"]]
            rep["problems"].append(f"動き {mo.name}: 干渉あり（{', '.join(bad)}）")
        if images:
            render.motion_sheet(out / "img" / f"motion_{mo.name}.png", f"{mo.name}（{mo.moving} → {', '.join(mo.fixed)}）", frames)
        rep["motions"].append(mr)
        dmin = [s["min_distance_mm"] for s in mr["states"] if s.get("min_distance_mm") is not None]
        log(f"{'✓' if mr['ok'] else '✗'} 動き {mo.name}: {len(mr['states'])} 状態, "
            f"干渉 {sum(not s['ok'] for s in mr['states'])}, 最小すき間 {min(dmin) if dmin else '-'} mm")

    # ---- 組立（単純な配置）----
    for asm in prj.assemblies:
        placed = [(n, shapes[n].moved(loc)) for n, loc in asm.placements.items() if n in shapes]
        if not placed:
            continue
        comp = Compound(children=[s for _, s in placed])
        export_step(comp, str(out / "step" / f"assembly_{asm.name}.step"))
        pairs = []
        for i in range(len(placed)):
            for j in range(i + 1, len(placed)):
                r = interference(placed[i][1], placed[j][1])
                r["pair"] = [placed[i][0], placed[j][0]]
                pairs.append(r)
                if not r["ok"]:
                    rep["problems"].append(f"組立 {asm.name}: {placed[i][0]} と {placed[j][0]} が干渉")
        rep["assemblies"].append({"name": asm.name, "desc": asm.desc, "pairs": pairs})
        if images:
            render.assembly_sheet(out / "img" / f"assembly_{asm.name}.png", f"組立 {asm.name} — {asm.desc}",
                                  [(to_mesh(s), prj.parts[n].color, n) for n, s in placed], asm.section_angle)
        for x in plugins:
            if hasattr(x, "assembly"):
                ins = [Inst(n, n, _loc_matrix(loc)) for n, loc in asm.placements.items() if n in shapes]
                xk = hc("x_assembly", x.name, _ex.version(x), asm.name, [(i.name, keys[i.part], np.round(i.M, 4)) for i in ins])
                _ex.run(cache, xk, out / x.name, lambda x=x, ins=ins, asm=asm: x.assembly(prj, out / x.name, asm.name, ins, shapes),
                        log, f"{x.name} の組立 {asm.name}")

    # ---- 姿勢ごとの組立（多部品）と干渉検査 ----
    ctx = Context(prj, shapes, part_mass, part_centroid, cache, keys)
    if prj.layout_fn and prj.poses and motions:
        world = CollisionWorld({n: _coll_mesh(cache, keys[n], s) for n, s in shapes.items()})
        render_meshes = None
        for pname, pose in prj.poses.items():
            insts = prj.layout_fn(prj.p, pose)
            insts = [i for i in insts if i.part in shapes]
            coll = [i for i in insts if prj.parts[i.part].kind != "mass"]      # 質量だけの点は干渉に含めない
            hits, _ = world.check(coll, ignore=prj.pose_ignore, tol_mm3=1.0, cache=cache if cache.enabled else None, keys=keys)
            pr = {"name": pname, "pose": {k: v for k, v in pose.items() if not k.startswith("_")},
                  "desc": pose.get("_desc", ""), "instances": len(insts), "collisions": hits, "ok": not hits}
            rep["poses"].append(pr)
            if hits:
                rep["problems"].append(f"姿勢 {pname}: 干渉 {len(hits)} 組（例: {hits[0]['a']} × {hits[0]['b']} {hits[0]['overlap_mm3']} mm³）")
            log(f"{'✓' if not hits else '✗'} 姿勢 {pname}: 部品 {len(insts)} 個, 干渉 {len(hits)} 組"
                + (f" 例 {hits[0]['a']}×{hits[0]['b']} {hits[0]['overlap_mm3']}mm³" if hits else ""))
            ik = hc("pose_img", pname, pose.get("_desc", ""), [(i.name, keys[i.part], np.round(i.M, 4)) for i in insts], sorted((h["a"], h["b"]) for h in hits), kenzu_hash("render", "hq"))
            if images and pname in prj.pose_render and not cache.restore_file(ik, "png", out / "img" / f"pose_{pname}.png"):
                if render_meshes is None:
                    render_meshes = {n: to_mesh(s, tol=0.25, ang=0.35) for n, s in shapes.items()}
                items = [(render_meshes[i.part], i.M, prj.parts[i.part].color, i.name in {h["a"] for h in hits} | {h["b"] for h in hits})
                         for i in insts if prj.parts[i.part].kind not in ("zone", "mass")]
                render.robot_sheet(out / "img" / f"pose_{pname}.png", f"姿勢 {pname} — {pose.get('_desc', '')}", items)
                cache.store_file(ik, "png", out / "img" / f"pose_{pname}.png")
        # 最初の姿勢を代表として質量・重心・STEP
        first = next(iter(prj.poses))
        insts = [i for i in prj.layout_fn(prj.p, prj.poses[first]) if i.part in shapes]
        total, com, rows = mass_properties(insts, part_mass, part_centroid)
        rep["mass"] = {"pose": first, "total_g": round(total, 1), "com_mm": [round(float(v), 1) for v in com],
                       "by_part": {k: {"count": v[0], "mass_g": round(v[1], 1)} for k, v in sorted(rows.items(), key=lambda kv: -kv[1][1])}}
        log(f"  質量 {total:.0f} g, 重心 ({com[0]:.1f}, {com[1]:.1f}, {com[2]:.1f}) mm  [{first}]")
        # 部品表の個数（qty）と、実際に置いた数が合っているか（qty=0 は集計しない部品）
        if not only_parts:
            from collections import Counter
            cnt = Counter(i.part for i in insts)
            for n, d in prj.parts.items():
                if d.kind in ("printed", "purchased") and d.qty > 0 and cnt.get(n, 0) != d.qty:
                    rep["problems"].append(f"部品 {n}: 個数 qty={d.qty} が、姿勢 {first} に置いた {cnt.get(n, 0)} 個と合わない")
        ak = hc("assembly", first, [(i.name, keys[i.part], np.round(i.M, 4)) for i in insts], kenzu_hash("build"))
        try:
            if not cache.restore_file(ak, "step", out / "step" / f"assembly_{first}.step"):
                export_assembly(prj, insts, shapes, out / "step" / f"assembly_{first}.step", f"{prj.name}_{first}")
                cache.store_file(ak, "step", out / "step" / f"assembly_{first}.step")
        except Exception as e:
            log(f"  組立 STEP の出力を省略: {e}")
        # 見た目のよい組立図（PyVista があれば）
        if images and getattr(prj, "renders", None):
            from . import hq
            if hq.available():
                for rd in prj.renders:
                    try:
                        pz = prj.poses[rd["pose"]] if isinstance(rd["pose"], str) else rd["pose"]
                        rk = hc("render", sorted((k, repr(v)) for k, v in rd.items()), [(i.name, keys.get(i.part), np.round(i.M, 4)) for i in prj.layout_fn(prj.p, pz)], kenzu_hash("hq"))
                        dst = out / "img" / f"render_{rd['name']}.png"
                        if cache.restore_file(rk, "png", dst):
                            continue
                        hq.render_pose(prj, rd["pose"], dst, view=rd.get("view", "iso"),
                                       hide=rd.get("hide", ()), ghost=rd.get("ghost", ()), shapes=shapes,
                                       size=rd.get("size", (1600, 1100)), zoom=rd.get("zoom", 1.0))
                        cache.store_file(rk, "png", dst)
                    except Exception as e:
                        log(f"  組立図 {rd['name']} を省略: {e}")
            else:
                log("  （PyVista が無いので見た目の組立図は省略）")
        for x in plugins:
            if hasattr(x, "assembly"):
                xk = hc("x_assembly", x.name, _ex.version(x), first, [(i.name, i.part, keys[i.part], np.round(i.M, 4)) for i in insts])
                _ex.run(cache, xk, out / x.name, lambda x=x: x.assembly(prj, out / x.name, first, insts, shapes), log, f"{x.name} の組立 {first}")

    # ---- 独自の検査 ----
    for cname, fn in prj.checks.items():
        try:
            r = fn(ctx)
        except Exception as e:
            r = {"ok": False, "summary": f"検査の実行に失敗: {type(e).__name__}: {e}"}
        r["name"] = cname
        rep["checks"].append(r)
        if not r.get("ok", False):
            rep["problems"].append(f"検査 {cname}: {r.get('summary', '')}")
        log(f"{'✓' if r.get('ok') else '✗'} 検査 {cname}: {r.get('summary', '')}")

    # ---- 公式の外形との照合（Ref のある購入品） ----
    if refs and any(d.ref is not None and n in shapes for n, d in prj.parts.items()):
        from . import ref as _ref
        from .cache import file_hash
        first = next(iter(prj.poses), None)
        files = [(n, d.ref.key(), file_hash(p_) if (p_ := _ref.resolve(prj, d.ref)) else None) for n, d in prj.parts.items() if d.ref is not None]
        lay = [(i.name, keys.get(i.part), np.round(i.M, 4)) for i in prj.layout_fn(prj.p, prj.poses[first])] if first and prj.layout_fn else []
        rk = hc("refcheck", files, lay, sorted(map(tuple, prj.ref_ignore)), tuple(prj.ref_against), kenzu_hash("ref"))
        rr = cache.get_obj(rk)
        if rr is None:
            try:
                rr = _ref.check(prj, None, cache, log, shapes, keys)
                cache.put_obj(rk, rr)
            except Exception as e:
                rr = {"parts": {}, "poses": {}, "problems": [f"照合の実行に失敗: {type(e).__name__}: {e}"], "skipped": []}
        n_ok = len(rr["parts"])
        det = [f"{n}: 公式の外形は kenzu の形から最大 {r['outside_max_mm']} mm はみ出す（0.5 mm を超える点 {r['outside_share'] * 100:.1f}%"
               + (f"、いちばん外は {tuple(r['outside_at_mm'])}" if r.get("outside_at_mm") else "") + "）" for n, r in rr["parts"].items()]
        det += rr["problems"] + rr["skipped"]
        r = {"name": "公式の外形との照合", "ok": not rr["problems"], "details": det, "result": rr,
             "summary": f"公式データのある購入品 {n_ok} 個" + (f"（{len(rr['skipped'])} 個はファイルが無く省略）" if rr["skipped"] else "")
             + ("、印刷部品への食い込みなし" if not rr["problems"] else f"、食い込み {len(rr['problems'])} 組")}
        rep["checks"].append(r)
        rep["problems"] += [f"公式の外形: {x}" for x in rr["problems"]]
        log(f"{'✓' if r['ok'] else '✗'} 検査 {r['name']}: {r['summary']}")

    # ---- 有限要素法（build --fem） ----
    if fem and prj.fem_fn is not None:
        from . import fem as _fem
        try:
            R, md = _fem.run(prj, None, None, log, cache)
            (out / "fem.md").write_text(md, encoding="utf-8")
            low = [x for x in R if x["sf"] < prj.fem_min_sf]
            lo = min(R, key=lambda x: x["sf"]) if R else None
            r = {"name": "強度（有限要素法）", "ok": not low,
                 "summary": f"{len(R)} 件、最小の安全率 {lo['sf']:.1f}（{lo['part']}、{lo['case']}）、基準 {prj.fem_min_sf:g}" if lo else "荷重の場合なし",
                 "table": [["部品", "荷重", "層はがし MPa", "層間せん断 MPa", "主応力 MPa", "安全率", "たわみ mm"]]
                 + [[x["part"], x["case"], round(x["layer"], 1), round(x["shear"], 1), round(x["principal"], 1), round(x["sf"], 1), round(x["disp"], 2)] for x in R]}
        except Exception as e:
            r = {"name": "強度（有限要素法）", "ok": False, "summary": f"実行に失敗: {type(e).__name__}: {e}"}
        rep["checks"].append(r)
        if not r["ok"]:
            rep["problems"].append(f"検査 {r['name']}: {r['summary']}")
        log(f"{'✓' if r['ok'] else '✗'} 検査 {r['name']}: {r['summary']}")

    cache.save()
    rep["ok"] = not rep["problems"]
    rep["elapsed_s"] = round(time.time() - t0, 1)
    if cache.enabled:
        rep["cache"] = dict(cache.hits)
        log("  " + cache.summary())
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (out / "report.md").write_text(report_md(rep), encoding="utf-8")
    log(("✓ すべての検査に合格" if rep["ok"] else "✗ 問題あり:\n  - " + "\n  - ".join(rep["problems"]))
        + f"（{rep['elapsed_s']} 秒）→ {out}")
    return rep


def report_md(rep) -> str:
    L = [f"# {rep['title']}", "", ("**結果: すべての検査に合格**" if rep["ok"] else "**結果: 問題あり**"), ""]
    for p in rep["problems"]:
        L.append(f"- ✗ {p}")
    if rep["notes"]:
        L += ["", "## 設計上の仮定・注意"] + [f"- {n}" for n in rep["notes"]]
    if rep.get("mass"):
        m = rep["mass"]
        L += ["", "## 質量と重心", "", f"- 合計 **{m['total_g']:.0f} g**（姿勢 `{m['pose']}`）",
              f"- 重心 (x, y, z) = {tuple(m['com_mm'])} mm", "", "| 部品 | 個数 | 質量 g |", "|---|---|---|"]
        for k, v in m["by_part"].items():
            L.append(f"| {k} | {v['count']} | {v['mass_g']} |")
    for c in rep.get("checks", []):
        L += ["", f"## 検査: {c['name']}（{'合格' if c.get('ok') else '不合格'}）", "", c.get("summary", "")]
        if c.get("table"):
            hdr = c["table"][0]
            L += ["", "| " + " | ".join(map(str, hdr)) + " |", "|" + "---|" * len(hdr)]
            for row in c["table"][1:]:
                L.append("| " + " | ".join(map(str, row)) + " |")
        for line in c.get("details", []):
            L.append(f"- {line}")
    L += ["", "## パラメータ", "", "| 名前 | 値 | 説明 |", "|---|---|---|"]
    for x in rep["params"]:
        L.append(f"| `{x['name']}` | {x['value']} {x['unit']} | {x['desc']} |")
    L += ["", "## 部品", "", "| 部品 | 種類 | 個数 | 質量 g | 外形 mm | 形状 | 印刷高さ | 要サポート | ブリッジ | ベッド |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n, p in rep["parts"].items():
        if "health" not in p:
            L.append(f"| {n} | 生成失敗: {p.get('error')} | | | | | | | | |")
            continue
        h = p["health"]
        pr = p.get("print")
        L.append(f"| {n} | {p['kind']} | {p['qty']} | {p['mass_g']} | {' × '.join(map(str, h['bbox_mm']))} | {'OK' if h['ok'] else 'NG'} | "
                 + (f"{pr['height_mm']} mm | {pr['overhang']['needs_support']} | {pr['overhang']['bridges']} | {'OK' if pr.get('fits_bed', True) else 'NG'} |" if pr else "— | — | — | — |"))
    for n, p in rep["parts"].items():
        regs = p.get("print", {}).get("overhang_regions", [])
        if regs:
            L += ["", f"### {n} の張り出し面", ""]
            for r in regs:
                L.append(f"- z={r['z_mm']}mm, 面積 {r['area_mm2']}mm², 支えなし距離 {r['max_unsupported_mm']}mm → {r['label']}")
    if rep.get("poses"):
        L += ["", "## 姿勢ごとの干渉検査", "", "| 姿勢 | 説明 | 部品数 | 干渉 |", "|---|---|---|---|"]
        for ps in rep["poses"]:
            L.append(f"| {ps['name']} | {ps['desc']} | {ps['instances']} | {len(ps['collisions'])} |")
        for ps in rep["poses"]:
            for h in ps["collisions"][:10]:
                L.append(f"- {ps['name']}: {h['a']} × {h['b']} 重なり {h['overlap_mm3']} mm³")
    for m in rep["motions"]:
        L += ["", f"## 動き: {m['name']}（{'干渉なし' if m['ok'] else '干渉あり'}）", "", m["desc"], "",
              "| 状態 | 重なり mm³ | 最小すき間 mm |", "|---|---|---|"]
        for s in m["states"]:
            L.append(f"| {s['label']} | {s['overlap_mm3']} | {s['min_distance_mm']}{'（接触）' if s.get('contact') else ''} |")
    for a in rep["assemblies"]:
        L += ["", f"## 組立: {a['name']}", "", a["desc"], ""]
        for p in a["pairs"]:
            L.append(f"- {p['pair'][0]} × {p['pair'][1]}: 重なり {p['overlap_mm3']} mm³, 最小すき間 {p['min_distance_mm']} mm")
    return "\n".join(L) + "\n"
