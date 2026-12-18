from kenzu.assembly import Inst, Ry, T
from .base import project

project.poses = {"stand": {"arm": 0.0, "_desc": "腕をまっすぐ立てる"}, "lean": {"arm": 45.0, "_desc": "腕を 45° 倒す"}}
project.pose_ignore = [("arm", "motor")]       # 腕の付け根はモーターの上面に載る（設計上の接触）


@project.layout
def layout(p, pose):
    zm = p.plate_t + p.lift
    return [Inst("plate", "plate"), Inst("motor", "motor", T(0, 0, zm)),
            Inst("arm", "arm", T(0, 0, zm + 12) @ Ry(pose["arm"])),
            Inst("bracket_L", "bracket_L", T(-60, 20, p.plate_t)), Inst("bracket_R", "bracket_R", T(-60, -20, p.plate_t)),
            Inst("beam", "beam", T(0, 0, 200))]
