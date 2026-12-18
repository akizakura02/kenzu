import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def motor_ref(path):
    """モーターの「公式の外形」: kenzu の円柱（半径 8、高さ 12）に、下へ 2 mm・横へ 3 mm の出っ張りを足したもの"""
    import trimesh
    body = trimesh.creation.cylinder(radius=8, height=12, sections=96)
    body.apply_translation((0, 0, 6))
    boss = trimesh.creation.box((6, 6, 2))
    boss.apply_translation((0, 0, -1))
    tab = trimesh.creation.box((3, 4, 4))
    tab.apply_translation((9.5, 0, 6))
    trimesh.util.concatenate([body, boss, tab]).export(path)


@pytest.fixture
def mini(tmp_path):
    d = tmp_path / "mini_prj"
    shutil.copytree(ROOT / "tests" / "mini", d, ignore=shutil.ignore_patterns("__pycache__", ".kenzu_cache", "out"))
    motor_ref(d / "motor_ref.stl")
    return d
