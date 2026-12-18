"""公式サイトの ST3215.step（実物に近い形）と、project.py のサーボ寸法・ブラケットを突き合わせる。
  python projects/quadruped/tools/check_servo_step.py ST3215.step
(1) 主な寸法の比較  (2) 全姿勢でサーボとブラケットが食い込まないか  (3) 差し込みの途中で引っかからないか
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from build123d import GeomType, import_step

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from kenzu.assembly import CollisionWorld, Inst       # noqa: E402
from kenzu.build import load_project                  # noqa: E402
from kenzu.geom import as_shape, to_mesh              # noqa: E402

AXIS_X, MID_Y = -25.5, -9.025                        # STEP の中での出力軸の x と、両ホーン面の中間の y
M = np.array([[-1, 0, 0, AXIS_X], [0, 0, 1, 0], [0, 1, 0, -MID_Y], [0, 0, 0, 1]], float)   # STEP → J 座標


def holes(solid, r):
    """軸が y 方向で半径 r の穴 → {(J x, J y)}"""
    out = set()
    for f in solid.faces():
        if f.geom_type == GeomType.CYLINDER and abs(f.radius - r) < 0.02 and abs(f.axis_of_rotation.direction.Y) > 0.99:
            q = f.axis_of_rotation.position
            out.add((round(-(q.X - AXIS_X), 2) + 0.0, round(q.Z, 2) + 0.0))
    return sorted(out)


def main():
    path = Path(sys.argv[1])
    sol = {("drv" if i == 6 else "idl" if i == 7 else "top" if i == 1 else "bot" if i == 2 else f"s{i}"): s
           for i, s in enumerate(import_step(str(path)).solids())}
    ms = {}
    for n, s in sol.items():
        m = to_mesh(s, tol=0.02, ang=0.15)
        m.apply_transform(M)
        if not m.is_volume:                          # 継ぎ目の頂点がわずかにずれている STEP なので、まとめ直す
            m.merge_vertices(digits_vertex=3)
            m.update_faces(m.nondegenerate_faces())
            trimesh.repair.fill_holes(m)
            trimesh.repair.fix_normals(m)
        ms[n] = m
    print("閉じた立体:", {n: bool(m.is_volume) for n, m in ms.items()})
    prj = load_project(HERE.parent / "project.py")
    p = prj.p
    lo = np.min([m.bounds[0] for m in ms.values()], axis=0)
    hi = np.max([m.bounds[1] for m in ms.values()], axis=0)
    rows = [("出力軸 → 自由側の端", hi[0], p.sv_free), ("出力軸 → 根元側の端", -lo[0], p.sv_dead), ("幅の半分", hi[1], p.sv_hy),
            ("駆動側のケース面", ms["top"].bounds[1][2], p.sv_hz), ("駆動ホーンの面", ms["drv"].bounds[1][2], p.horn_top),
            ("補助ホーンの面", -ms["idl"].bounds[0][2], p.horn_bot), ("補助側のボスの先", -ms["bot"].bounds[0][2], p.horn_bot + 0.55)]
    print(f"{'寸法':<14}  STEP   設計値   差")
    for n, a, b in rows:
        print(f"{n:<14} {a:6.2f} {b:6.2f} {b - a:+.2f}")
    print("ホーンのねじ穴 (STEP):", holes(sol["drv"], 1.25), " 設計: ±", p.horn_pcd, "（中心から", round(p.horn_pcd * 2 ** .5, 2), "mm）")
    print("ケースのねじ穴 駆動側 (STEP):", holes(sol["top"], 0.8), " 設計:", (-p.scr_drv, p.scr_y))
    print("ケースのねじ穴 補助側 (STEP):", holes(sol["bot"], 0.8), " 設計:", (-p.scr_idl, p.scr_y))

    # ブラケットは設計どおり、サーボだけ実物の形に差し替えて調べる
    parts = {n: to_mesh(as_shape(d.fn(p)), tol=0.03, ang=0.12) for n, d in prj.parts.items() if d.kind == "printed"}
    parts.update({f"real_{n}": m for n, m in ms.items()})
    world = CollisionWorld(parts)
    printed = {n for n, d in prj.parts.items() if d.kind == "printed"}

    def volume(servo, M_s, others):
        v = 0.0
        for n in ms:
            a = world.placed(Inst("r", f"real_{n}", M_s))
            for o in others:
                v = max(v, (a ^ world.placed(o)).volume())
        return v
    worst = (0.0, "")
    for pose in prj.poses.values():
        insts = prj.layout_fn(p, pose)
        pr = [i for i in insts if i.part in printed]
        for s in (i for i in insts if i.part == "servo" and i.name[1] == "L"):      # 左右対称なので左の脚だけ
            near = [o for o in pr if o.name[:2] == s.name[:2] or o.part in ("chassis", "top_cover")]
            v = volume(s, s.M, near)
            if v > worst[0]:
                worst = (v, f"{pose.get('_desc', '')[:20]} {s.name}")
    print(f"全 {len(prj.poses)} 姿勢でのサーボとブラケットの食い込み: 最大 {worst[0]:.3f} mm³ {worst[1]}")
    by = {i.name: i for i in prj.layout_fn(p, {leg: (0, 0, 0) for leg in ("FL", "FR", "RL", "RR")})}
    steps = sys.modules[prj.layout_fn.__module__]._assembly_steps(p) if prj.layout_fn.__module__ in sys.modules else prj.layout_fn.__globals__["_assembly_steps"](p)
    bad = worst[0] > 1.0
    for label, mov, fix, states in steps:
        if not label.startswith("FL"):
            continue
        v = 0.0
        for S in states:
            for a, A in [(m, S) for m in mov]:
                for f in fix:
                    ia, jf = by[a], by[f]
                    if ia.part == "servo" and jf.part in printed:
                        v = max(v, volume(ia, A @ ia.M, [jf]))
                    elif jf.part == "servo" and ia.part in printed:
                        v = max(v, volume(jf, jf.M, [Inst("m", ia.part, A @ ia.M)]))
        bad |= v > 1.0
        print(f"  {label}: 最大の食い込み {v:.3f} mm³ {'OK' if v <= 1.0 else '引っかかる'}")
    print("結果:", "問題あり" if bad else "問題なし")
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
