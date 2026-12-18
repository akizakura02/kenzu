"""kenzu の基本の動き（python -m pytest tests）。全部で 1〜2 分"""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from kenzu import build, load_project


def run(d, out="out", **kw):
    prj = load_project(d / "project.py")
    for k, v in kw.pop("set", {}).items():
        prj.p.set(k, str(v))
    return build(prj, d / out, images=False, log=lambda *a, **k: None, **kw)


def strip(rep):
    rep = json.loads(json.dumps(rep, default=float))
    for k in ("elapsed_s", "cache"):
        rep.pop(k, None)
    return rep


def test_build_and_checks(mini):
    rep = run(mini)
    assert rep["ok"], rep["problems"]
    assert set(rep["parts"]) == {"plate", "motor", "arm", "bracket_L", "bracket_R", "beam"}
    assert [p["name"] for p in rep["poses"]] == ["stand", "lean"]
    assert all(not p["collisions"] for p in rep["poses"])
    assert (mini / "out" / "step" / "arm.step").is_file() and (mini / "out" / "stl" / "arm.stl").is_file()
    # 反転した部品は y が反対
    b = rep["parts"]["bracket_R"]["health"]["bbox_mm"]
    assert b == rep["parts"]["bracket_L"]["health"]["bbox_mm"]


def test_cache_reuse_and_invalidation(mini):
    r1 = run(mini)
    assert r1["cache"]["part"] == 0
    t = time.time()
    r2 = run(mini, "out2")
    assert r2["cache"]["part"] == 6 and r2["cache"]["part_miss"] == 0
    assert r2["cache"]["pair"] > 0 and r2["cache"]["pair_miss"] == 0
    assert strip(r1) == strip(r2)
    # パラメータを変えると、それを読む部品だけ作り直す
    r3 = run(mini, "out3", set={"arm_len": 70})
    assert r3["cache"]["part_miss"] == 1
    assert r3["parts"]["arm"]["health"]["bbox_mm"][2] == 70
    # 配置だけのモジュールを直しても、部品は作り直さない
    lay = mini / "mini" / "layout.py"
    lay.write_text(lay.read_text(encoding="utf-8").replace("T(-60, 20,", "T(-62, 20,"), encoding="utf-8")
    r4 = run(mini, "out4")
    assert r4["cache"]["part_miss"] == 0
    # 部品のモジュールを直すと、そこの部品を作り直す（別のモジュールの部品はそのまま）
    pp = mini / "mini" / "parts.py"
    pp.write_text(pp.read_text(encoding="utf-8").replace("Cylinder(8, 12", "Cylinder(8.0, 12.0"), encoding="utf-8")
    r5 = run(mini, "out5")
    assert r5["cache"]["part_miss"] == 6
    # キャッシュを使わない
    r6 = run(mini, "out6", use_cache=False)
    assert "cache" not in r6 and strip(r6)["parts"] == strip(r5)["parts"]


def test_collision_detected(mini):
    rep = run(mini, set={"lift": -2})          # モーターが板に 2 mm めり込む
    assert not rep["ok"]
    assert any(h["a"] in ("plate", "motor") and h["b"] in ("plate", "motor") for h in rep["poses"][0]["collisions"])


def test_rom(mini):
    from kenzu.rom import sweep
    prj = load_project(mini / "project.py")
    r = sweep(prj, "arm", "stand", -150, 150, 1)
    # 腕（長さ 80、太さ 10、付け根は板の上 20 mm）は約 ±104° で板に当たる
    for side in ("hit_lo", "hit_hi"):
        assert r[side] is not None and 95 <= abs(r[side]["value"]) <= 115
        assert any("plate" in (x["a"], x["b"]) for x in r[side]["pairs"])
    assert abs(r["lo"] + r["hi"]) <= 2


def test_ref_check(mini):
    from kenzu.ref import check
    prj = load_project(mini / "project.py")
    r = check(prj)
    assert 2.5 <= r["parts"]["motor"]["outside_max_mm"] <= 3.5       # 横の出っ張り 3 mm
    assert not r["problems"]                                         # 浮かせてあるので下の出っ張りは当たらない
    prj = load_project(mini / "project.py")
    prj.p.set("lift", "0")
    r = check(prj)
    assert any("plate" in x for x in r["problems"])                  # 下の出っ張り 2 mm が板に食い込む
    (mini / "motor_ref.stl").unlink()
    prj = load_project(mini / "project.py")
    r = check(prj)
    assert r["skipped"] and not r["problems"]


def test_fem_cantilever(mini):
    """片持ちばり: 先端荷重 F で、根元の曲げ応力 6FL/(b h²)、たわみ FL³/(3EI)"""
    from kenzu import fem
    prj = load_project(mini / "project.py")
    prj.fem_h = 1.0
    R, md = fem.run(prj, log=None)
    r = R[0]
    F, L, b, E = 10.0, 100.0, 10.0, 3200.0
    I = b ** 4 / 12
    sigma_4mm = F * (L - 4) * (b / 2) / I                           # 締結面から 4 mm 以内は除くので、その位置の値
    delta = F * L ** 3 / (3 * E * I)
    assert r["converged"]
    assert 0.75 * sigma_4mm <= r["principal"] <= 1.3 * sigma_4mm, (r["principal"], sigma_4mm)
    assert 0.75 * delta <= r["disp"] <= 1.15 * delta, (r["disp"], delta)
    assert "beam" in md
    print(f"片持ちばり: 応力 {r['principal']:.2f} / 理論 {sigma_4mm:.2f} MPa、たわみ {r['disp']:.3f} / 理論 {delta:.3f} mm")


def test_part_cli(mini):
    from kenzu.__main__ import main
    with pytest.raises(SystemExit) as e:
        main(["part", str(mini / "project.py"), "arm", "plate"])
    assert e.value.code == 0
    rep = json.loads((mini / "out" / "parts" / "report.json").read_text(encoding="utf-8"))
    assert set(rep["parts"]) == {"arm", "plate"}
    assert (mini / ".kenzu_cache").exists()
    main(["clean", str(mini / "project.py")])
    assert not (mini / ".kenzu_cache").exists()


class Names:
    """書き出しのプラグインの例: 部品名と位置を書くだけ"""
    name = "names"
    calls = 0

    def print_layout(self, prj, out, parts):
        Names.calls += 1
        p = out / "print.txt"
        p.write_text("\n".join(n for n, _, _ in parts), encoding="utf-8")
        return [p]

    def assembly(self, prj, out, name, insts, shapes):
        Names.calls += 1
        p = out / f"{name}.txt"
        p.write_text("\n".join(f"{i.name} {i.part} {i.M[:3, 3].round(1).tolist()}" for i in insts), encoding="utf-8")
        return [p]


def test_exporter_plugin(mini):
    Names.calls = 0
    prj = load_project(mini / "project.py")
    prj.exporters.append(Names())
    build(prj, mini / "out", images=False, log=lambda *a, **k: None)
    assert Names.calls == 2
    assert "arm" in (mini / "out" / "names" / "print.txt").read_text(encoding="utf-8")
    assert "motor motor [0.0, 0.0, 8.0]" in (mini / "out" / "names" / "stand.txt").read_text(encoding="utf-8")
    prj = load_project(mini / "project.py")
    prj.exporters.append(Names())
    build(prj, mini / "out2", images=False, log=lambda *a, **k: None)
    assert Names.calls == 2                                       # 変わっていないので呼ばずに前回のファイルを戻す
    assert (mini / "out2" / "names" / "stand.txt").is_file()
    prj = load_project(mini / "project.py")
    prj.exporters.append(Names())
    build(prj, mini / "out3", images=False, log=lambda *a, **k: None, exporters=False)
    assert not (mini / "out3" / "names").exists()
