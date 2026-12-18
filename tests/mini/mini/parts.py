from build123d import Align, Box, Cylinder, Pos

from kenzu import Ref
from .base import project

A = (Align.CENTER, Align.CENTER, Align.MIN)


@project.part(color="#888888", print_rotation=(0, 0, 0))
def plate(p):
    return Box(p.plate_l, 60, p.plate_t, align=A)


@project.part(kind="purchased", mass_g=50, ref=Ref("motor_ref.stl"))
def motor(p):
    return Cylinder(8, 12, align=A)


@project.part(print_rotation=(0, 90, 0))
def arm(p):
    return Box(10, 10, p.arm_len, align=A)


@project.part(qty=1)
def bracket_L(p):
    return Box(20, 10, 10, align=A) + Pos(5, 8, 0) * Box(10, 6, 10, align=A)


project.mirrored("bracket_L", "bracket_R")


@project.part(shell=2.0, infill=1.0)
def beam(p):
    return Box(100, p.beam_t, p.beam_t, align=(Align.MIN, Align.CENTER, Align.CENTER))
