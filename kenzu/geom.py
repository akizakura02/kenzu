"""形状 ↔ メッシュ変換と、断面（スライス）の計算。"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import trimesh
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import linemerge, unary_union
from build123d import export_stl, Compound, Shape, Location, Rot, Pos


def as_shape(obj) -> Shape:
    """BuildPart や Part など、build123d の色々な戻り値を Shape にそろえる。"""
    if hasattr(obj, "part") and not isinstance(obj, Shape):
        obj = obj.part
    if isinstance(obj, (list, tuple)):
        obj = Compound(children=list(obj))
    return obj


def to_mesh(shape: Shape, tol=0.01, ang=0.1) -> trimesh.Trimesh:
    """形状を三角形メッシュに。OCC は一度作った分割を形状に覚えているので、毎回消してから
    指定の細かさで分割し直す（消さないと、粗く指定しても前の細かい分割が使われる）。"""
    try:
        from OCP.BRepTools import BRepTools
        BRepTools.Clean_s(shape.wrapped)
    except Exception:
        pass
    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    try:
        export_stl(shape, path, tolerance=tol, angular_tolerance=ang)
        m = trimesh.load(path, force="mesh")
    finally:
        os.remove(path)
    m.merge_vertices()
    return m


def print_oriented(shape: Shape, rotation) -> Shape:
    """回転してから、底面を z=0、XY の中心を原点に置く（ベッドに置いた状態）。"""
    rx, ry, rz = rotation
    s = shape.moved(Rot(rx, ry, rz))
    bb = s.bounding_box()
    return s.moved(Pos(-(bb.min.X + bb.max.X) / 2, -(bb.min.Y + bb.max.Y) / 2, -bb.min.Z))


def _polys_from_segments(seg2d: np.ndarray):
    """平面で切った線分 (N,2,2) → 穴つき多角形。
    線分をつないで閉じた輪郭にし、各輪郭の内側を偶奇ルールで重ねる（入れ子の穴にも対応）。"""
    if len(seg2d) == 0:
        return Polygon()
    lines = [tuple(map(tuple, s)) for s in np.round(seg2d, 5) if not np.allclose(s[0], s[1])]
    merged = linemerge(lines)
    rings = [merged] if merged.geom_type == "LineString" else list(merged.geoms)
    result = Polygon()
    for r in rings:
        if len(r.coords) < 4:
            continue
        poly = Polygon(r.coords).buffer(0)
        if poly.area > 1e-9:
            result = result.symmetric_difference(poly)
    return result.buffer(0)


def section_z(mesh: trimesh.Trimesh, z: float):
    """高さ z の水平断面（XY 平面の多角形）。"""
    lines = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])
    return _polys_from_segments(lines[:, :, :2] if len(lines) else np.zeros((0, 2, 2)))


def section_vertical(mesh: trimesh.Trimesh, angle_deg: float = 0.0):
    """Z 軸を含み、X 軸から angle_deg 回した鉛直断面。2D 座標は (半径方向, z)。"""
    a = np.radians(angle_deg)
    normal = np.array([-np.sin(a), np.cos(a), 0.0])
    lines = trimesh.intersections.mesh_plane(mesh, normal, [0, 0, 0])
    if not len(lines):
        return Polygon()
    u = np.array([np.cos(a), np.sin(a), 0.0])
    seg2d = np.stack([lines @ u, lines[:, :, 2]], axis=-1)
    return _polys_from_segments(seg2d)


def iter_polys(g):
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]
