"""プロジェクト定義：パラメータ・部品・動き（モーション）・組立。

設計の考え方
- 寸法はすべて `Project.param()` で名前・説明・単位つきで登録する（レポートに一覧が載る）。
- 部品は「パラメータ → build123d の形状」を返す関数として書く。部品同士の関係は
  同じパラメータを参照することで表現する（片方を直せば相手も追従する）。
- 部品は共通の「設計座標系」で書く。印刷の向きは `print_rotation` で別に指定する。
- 動き（差し込み・ひねり等）は状態のリストで表し、各状態で干渉を自動検査する。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from build123d import Location, Rot, Pos

from .cache import note_param as _note


@dataclass
class Param:
    name: str
    value: Any
    desc: str = ""
    unit: str = "mm"
    group: str = ""


class Params:
    """`p.inner_d` のように属性で値を取り出せるパラメータ集合。"""

    def __init__(self):
        object.__setattr__(self, "_items", {})

    def add(self, prm: Param):
        self._items[prm.name] = prm

    def __getattr__(self, name):
        items = object.__getattribute__(self, "_items")
        if name in items:
            _note(name)
            return items[name].value
        raise AttributeError(f"パラメータ '{name}' は定義されていません")

    def __setattr__(self, name, value):
        raise AttributeError("パラメータは Project.param() で定義し、--set で上書きしてください")

    def set(self, name, value):
        if name not in self._items:
            raise KeyError(f"パラメータ '{name}' は定義されていません（候補: {', '.join(self._items)}）")
        old = self._items[name].value
        if isinstance(old, bool):
            value = str(value).lower() in ("1", "true", "yes", "on")
        elif isinstance(old, int):
            value = int(float(value))
        elif isinstance(old, float):
            value = float(value)
        self._items[name].value = value

    def items(self):
        return list(self._items.values())

    def as_dict(self):
        for k in self._items:
            _note(k)
        return {k: v.value for k, v in self._items.items()}

    def get(self, name, default=None):
        items = object.__getattribute__(self, "_items")
        if name in items:
            _note(name)
            return items[name].value
        return default


@dataclass
class PartDef:
    name: str
    fn: Callable
    color: str = "#e08a3c"
    desc: str = ""
    print_rotation: tuple = (0, 0, 0)   # 印刷の向きにする回転（度, X→Y→Z の順）
    printable: bool = True              # 印刷する部品か（基準形状だけの部品は False）
    kind: str = "printed"               # printed / purchased（購入品の外形）/ zone（配線などの立入禁止領域）/ mass（質量だけの点）
    mass_g: float | None = None         # 購入品の質量。印刷品は体積 × 密度 × 充填率で推定
    density: float = 1.24               # g/cm³（PLA 1.24, PETG 1.27, TPU 1.21）
    fill: float = 0.6                   # 実効充填率（壁＋インフィルの体積比の目安）
    material: str = "PLA"
    qty: int = 1                        # 1 台あたりの個数（印刷・購入数の集計用）
    mirror_of: str | None = None        # 鏡像部品なら元の部品名
    shell: float | None = None          # 外壁の厚み mm（infill と一緒に指定すると、質量を「外壁＋中身」で計算。fill は使わない）
    infill: float | None = None         # 中身の充填率 0〜1
    deps: tuple = ()                    # 部品の関数が読むデータファイル（プロジェクトのフォルダからの相対パス）。変わるとキャッシュを捨てる
    ref: object = None                  # 購入品の公式の外形データ（Ref）。照合と干渉検査に使う


def part_mass_g(d: PartDef, shape) -> float:
    """部品 1 個の質量 [g]。購入品は mass_g、印刷品は 体積 × 密度 × 充填率。
    shell / infill を指定した印刷品は、表面から shell mm を中身の詰まった壁、残りを infill とみなす。"""
    if d.kind == "zone":
        return 0.0
    if d.mass_g is not None:
        return float(d.mass_g)
    v = float(shape.volume)
    if d.shell is not None and d.infill is not None:
        wall = min(v, float(shape.area) * d.shell * 0.92)      # 0.92 = 角で壁が重なる分の補正
        return (wall + d.infill * (v - wall)) / 1000.0 * d.density
    return v / 1000.0 * d.density * d.fill


@dataclass
class MotionState:
    label: str
    location: Location
    section_angle: float = 0.0          # 断面図を切る角度（Z 軸まわり, 度）


@dataclass
class Motion:
    name: str
    moving: str
    fixed: list
    states: list
    desc: str = ""


@dataclass
class Assembly:
    name: str
    placements: dict                    # 部品名 → Location
    desc: str = ""
    section_angle: float = 0.0


class Project:
    def __init__(self, name: str, title: str = "", desc: str = ""):
        self.name = name
        self.title = title or name
        self.desc = desc
        self.p = Params()
        self.parts: dict[str, PartDef] = {}
        self.motions: list[Motion] = []
        self.assemblies: list[Assembly] = []
        self.printer = dict(max_overhang_deg=50.0, ok_overhang_mm=2.0, max_bridge_mm=15.0, layer_mm=0.2)
        self.bed = None                 # (幅, 奥行, 高さ) mm。設定するとベッドに収まるか検査する
        self.bed_margin = 4.0           # ベッドの縦横から差し引く余裕（合計 mm）
        self.renders = []               # 見た目の組立図 [{name, pose, view, hide, ghost}]（PyVista が必要）
        self.exporters: list = []       # 追加の書き出し（kenzu.exporters を参照）
        self.robot = None               # シミュレーション用の書き出し（kenzu.robot.RobotSpec）
        self.notes: list[str] = []
        self.layout_fn = None           # layout(p, pose) -> list[Inst]
        self.poses: dict = {}           # 姿勢名 -> 関節角度などの辞書
        self.pose_ignore: list = []     # 干渉検査で無視するペア（設計上の接触）
        self.pose_render: list = []     # 画像にする姿勢名
        self.checks: dict = {}          # 独自の検査（名前 -> 関数）
        self.fem_fn = None              # 有限要素法の荷重の場合（@project.fem_cases）
        self.fem_material: dict = {}    # 材料の値の上書き（kenzu.fem.MATERIAL を参照）
        self.fem_h = 1.5                # ボクセルの大きさ mm
        self.fem_min_sf = 2.0           # build --fem で合格とする安全率
        self.ref_ignore: list = []      # 公式の外形との照合で除く組（kenzu.ref を参照）
        self.ref_against: tuple = ()    # 公式の外形と照合する相手に加える購入品の名前の頭（既定は印刷部品だけ）
        self.root = None                # project.py のフォルダ（load_project が設定。キャッシュの置き場所）
        self.source = None

    # ---- パラメータ ----
    def param(self, name, value, desc="", unit="mm", group=""):
        self.p.add(Param(name, value, desc, unit, group))
        return value

    # ---- 部品 ----
    def part(self, name=None, *, color="#e08a3c", desc="", print_rotation=(0, 0, 0), printable=True,
             kind="printed", mass_g=None, density=1.24, fill=0.6, material="PLA", qty=1, shell=None, infill=None, deps=(), ref=None):
        """部品を登録する。deps = 関数が読むデータファイル、ref = 購入品の公式の外形（kenzu.Ref）"""
        def deco(fn):
            n = name or fn.__name__
            pr = printable and kind == "printed"
            self.parts[n] = PartDef(n, fn, color, desc or (fn.__doc__ or "").strip(), tuple(print_rotation), pr,
                                    kind, mass_g, density, fill, material, qty, None, shell, infill, tuple(deps), ref)
            return fn
        return deco

    def mirrored(self, src, name, qty=None, desc=None):
        """左右反転した部品を登録する（元部品のローカル Y を反転）。"""
        from build123d import Plane, mirror
        d = self.parts[src]

        def fn(p, _d=d):
            from .geom import as_shape
            return mirror(as_shape(_d.fn(p)), Plane.XZ)
        rx, ry, rz = d.print_rotation if d.print_rotation else (0, 0, 0)
        rot = (-rx, ry, -rz)            # Y 反転 S に対し S·R·S = Rz(−rz)·Ry(ry)·Rx(−rx)：元部品と鏡像の向きで印刷
        self.parts[name] = PartDef(name, fn, d.color, desc or (d.desc + "（左右反転）"), rot, d.printable,
                                   d.kind, d.mass_g, d.density, d.fill, d.material, qty or d.qty, mirror_of=src,
                                   shell=d.shell, infill=d.infill, deps=d.deps)

    # ---- 組立と姿勢 ----
    def layout(self, fn):
        self.layout_fn = fn
        return fn

    def fem_cases(self, fn):
        """有限要素法の荷重の場合を返す関数を登録する（kenzu.fem を参照）"""
        self.fem_fn = fn
        return fn

    def check(self, name):
        def deco(fn):
            self.checks[name] = fn
            return fn
        return deco

    # ---- 動き ----
    def motion(self, name, moving, fixed, states, desc=""):
        fixed = [fixed] if isinstance(fixed, str) else list(fixed)
        sts = []
        for s in states:
            if isinstance(s, MotionState):
                sts.append(s)
            else:
                sts.append(MotionState(*s))
        self.motions.append(Motion(name, moving, fixed, sts, desc))

    def assembly(self, name, placements, desc="", section_angle=0.0):
        self.assemblies.append(Assembly(name, dict(placements), desc, section_angle))

    def note(self, text):
        """設計上の仮定・注意をレポートに残す。"""
        self.notes.append(text)


# ---- 動きを作るための小さなヘルパー ----
def twist_insert_states(insert_from: float, twist_deg: float, steps_insert=6, steps_twist=6, axis_z=True):
    """Z 方向に差し込んでから Z 軸まわりにひねる、バヨネット式の状態列。"""
    out = []
    for i in range(steps_insert + 1):
        z = insert_from * (1 - i / steps_insert)
        out.append(MotionState(f"差し込み {z:.1f}mm", Pos(0, 0, z), 0.0))
    for i in range(1, steps_twist + 1):
        a = twist_deg * i / steps_twist
        out.append(MotionState(f"ひねり {a:.1f}°", Rot(0, 0, a), a))
    return out
