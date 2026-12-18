# kenzu — code CAD built by Claude that checks its own designs

English | [日本語](README.ja.md)

*kenzu* (検図) is the Japanese word for checking a drawing before it goes to the workshop.
This framework was designed and written by [Claude](https://www.anthropic.com/claude), Anthropic's AI model,
in conversation with its author while designing the robots in `projects/`. It is a community project and is not affiliated with or endorsed by Anthropic.

kenzu is a small framework on top of [build123d](https://github.com/gumyr/build123d) (OpenCascade) that lets an AI agent such as Claude
run the whole loop **design → automatic checks → look at the pictures → fix** on its own.
The same style of code handles a single bracket and a multi-joint robot with hundreds of parts.

Most text-to-CAD tools stop at "the shape looks right". kenzu is about the questions that come next:
does every part still fit in every pose, can the parts actually be inserted during assembly, will it print without supports,
is it strong enough, and does the robot you export to a simulator match the CAD?

![1.6 m humanoid designed with kenzu](projects/humanoid/docs/hero.png)

> **Status: alpha (0.2).** The checks are well exercised on the bundled projects, but none of the bundled robots
> has been printed and assembled yet. Treat the designs as examples, not as proven hardware.

## What it does

| Feature | Details |
|---|---|
| Parameters | All dimensions are defined in one place with a name, description and unit. Parts read them, so changing one value updates every part that depends on it |
| Parts | Each part is a function "parameters → shape". Kinds: `printed`, `purchased` (outline of a bought part), `zone` (keep-out space for cables, screw heads, tools) and `mass` (point mass for screws or wiring; not collision-checked) |
| Mirrored parts | `project.mirrored("thigh_in", "thigh_in_m")` registers a left/right copy; the print orientation is mirrored too |
| Print orientation | `print_rotation` per part. STL files are written already lying on the bed |
| Printability | Downward faces are classified as **small overhang / bridge / needs support**. A strip over a window in a thin wall, supported at both ends, counts as a bridge |
| Thin walls | Rays shot inward from the surface measure wall thickness and report spots thinner than `min_wall_mm` (default 0.8), ignoring sharp hole corners |
| Bed size | With `project.bed = (256, 256, 256)` each part is checked to fit in its print orientation |
| Motion checks | Insertion, twist-lock and similar motions are defined as a sequence of states; every state is checked for **interference volume and minimum clearance** |
| Poses and multi-part collisions | `@project.layout` maps "pose → placement (4×4 matrix) of every part". Every pair of parts is collision-checked in every pose of `project.poses` with Manifold |
| Mass and centre of mass | Printed parts use volume × density × infill (`shell=2.0, infill=0.4` means 2 mm walls and 40 % infill), purchased parts use `mass_g` |
| Custom checks | `@project.check("name")` adds design calculations such as balance, joint torque or battery life as pass/fail checks |
| Pictures for review | Parts (three views and a section, overhangs coloured), motion sections, assembly per pose, automatic close-ups of collisions, nicer renders (PyVista) |
| Reports | `report.json` for machines and `report.md` for people. The CLI prints a one-line summary per check |
| Output | STEP (parts and assemblies) and STL (in print orientation). Other formats can be added as exporter plugins (see below) |
| Incremental build | Each part gets a key from the source file of its function and the files it imports, the parameters it read and the kenzu version. Only changed parts are rebuilt. Check results, collision pairs (one computation per pair of parts and relative position, shared across poses), pictures and assembly STEP files are reused too (`.kenzu_cache/`) |
| Multi-module projects | Large projects import their own modules from the project folder (`hum/leg.py` and so on). They are reloaded on every build and never mix with another project's modules |
| Range of motion | `python -m kenzu rom <project> LL.3` turns a joint until something hits and reports both limits and the colliding parts |
| Vendor model check | Attach the maker's model to a purchased part with `ref=Ref("vendor/RS04.step", M=...)`. kenzu measures how far the real outline sticks out of the simplified kenzu shape and whether it cuts into printed parts in the assembly. Missing files are skipped, and paths like `$KENZU_VENDOR/...` keep data you may not redistribute outside the repository |
| FEM | Describe "part → fixed region and loads" in `@project.fem_cases`. A voxel FEM solver (C, needs gcc) gives safety factors that account for the layer direction of the print. `build --fem` makes it a pass/fail check |
| MCP server | `python -m kenzu mcp --root projects` lets agents such as Claude Code call kenzu's tools directly (build, part checks, pictures, range of motion, FEM, URDF) |
| Simulation | Describe the joint tree with `project.robot = RobotSpec(...)` to export URDF and MuJoCo MJCF. Link mass, centre of mass and inertia come from the parts. Every export checks the URDF forward kinematics against the kenzu layout and stands the robot up in MuJoCo. Joints driven by another joint (parallel linkages) use `Joint(..., mimic=("other_joint", ratio))` |

## Usage

```bash
pip install -e .                       # once. Add ".[render]" for nicer renders, ".[mcp]" for the MCP server, ".[sim]" for simulation
python -m kenzu build  projects/quadruped/project.py                  # build and run every check (writes out/; later builds redo only what changed)
python -m kenzu build  projects/quadruped/project.py --no-cache       # rebuild everything (python -m kenzu clean <project> deletes the cache)
python -m kenzu part   projects/quadruped/project.py thigh shank --img # build and check only these parts (seconds)
python -m kenzu build  projects/quadruped/project.py --set L1=110 -o out_long
python -m kenzu params projects/quadruped/project.py                  # list parameters
python -m kenzu view   projects/quadruped/project.py abd_in_crouch    # zoom in on collisions automatically
python -m kenzu view   projects/quadruped/project.py stand --focus 20,135,10,125,-120,45
python -m kenzu render projects/quadruped/project.py stand --view iso --hide top_cover --ghost chassis
python -m kenzu urdf   projects/quadruped/project.py                  # URDF / MJCF (verified when mujoco and yourdfpy are installed)
python -m kenzu build  projects/humanoid/project.py --no-images       # 1.6 m humanoid (about 2 min the first time, ~20 s afterwards)
python -m kenzu rom    projects/humanoid/project.py LL.3 RA.1 --step 1 # range of motion
python -m kenzu fem    projects/humanoid/project.py hip_bracket       # FEM (writes out/fem.md)
python -m kenzu refcheck projects/humanoid/project.py --all            # check against vendor models
python -m kenzu mcp    --root projects                                 # MCP server (stdio)
python -m pytest tests                                                # kenzu's own tests (about 20 s)
```

The exit code is 0 when every check passes and 1 otherwise.

### MCP server

Register it with Claude Code, for example:

```bash
claude mcp add kenzu -- python -m kenzu mcp --root /path/to/projects
```

Tools: `projects`, `params`, `build`, `check_parts`, `part_image`, `pose_view`, `rom`, `refcheck`, `fem`, `export_robot`, `report`.
Build logs go to stderr; tools return a short summary (the full report is in `out/report.md`).
`project.py` is executed as Python, so only point `--root` at folders you trust.

### About the cache

- It lives in `.kenzu_cache/` next to `project.py`. Keep it out of git (already in `.gitignore`).
- If a part function reads a data file (a dimension table, a STEP file), declare it with `@project.part(deps=("data/table.csv",))` so the part is rebuilt when the file changes.
- kenzu remembers which parameters each part function read last time and rebuilds the part only when one of those values changes. `p.get("name", default)` is recorded as well.
- A part that uses random numbers without a fixed seed will keep the same shape while it is cached.

### Exporter plugins

Other output formats (a scene for your own viewer, 3MF, ...) can be added without changing kenzu.
An exporter has a `name` and one or both of these methods, each returning the paths it wrote:

```python
class MyViewer:
    name = "myviewer"                                     # output goes to out/myviewer/

    def print_layout(self, prj, out, parts):              # parts: [(part name, shape in print orientation, colour)]
        ...
    def assembly(self, prj, out, name, insts, shapes):    # first pose and project.assembly(...): insts with 4x4 matrices, shapes by part name
        ...
```

Register it in `project.py` with `project.exporters.append(MyViewer())`, or for every project through a package entry point:

```toml
[project.entry-points."kenzu.exporters"]
myviewer = "my_package:MyViewer"
```

Results are cached like everything else (they are rebuilt when the shapes, placements or the exporter's source change).
`build --no-exporters` skips all plugins.

## Writing a project (minimal example)

```python
from build123d import *
from kenzu import Project

project = Project("example", title="Example")
p = project.p
project.param("hole_d", 10.0, "hole diameter")
project.param("clearance", 0.25, "clearance per side")

@project.part(color="#7a8ea8", desc="socket", print_rotation=(0, 0, 0))
def base(p):
    return Box(30, 30, 5) - Cylinder(p.hole_d / 2, 10)

@project.part(color="#e08a3c", desc="pin")
def pin(p):
    return Pos(0, 0, -2.5) * Cylinder(p.hole_d / 2 - p.clearance, 5)

project.motion("insert", moving="pin", fixed="base",
               states=[(f"z={z}", Pos(0, 0, z)) for z in (5, 2, 0)])
project.note("Assumptions and unmeasured values written here end up in the report")
```

### Many parts and joints (see `projects/quadruped`)

```python
from kenzu.assembly import Inst, T, Rx, Ry, Rz, frame

@project.part(kind="purchased", mass_g=55.0, desc="servo (outline)", qty=12)
def servo(p): ...

@project.part(kind="zone", desc="room for the connector and cable")
def servo_plug(p): ...

@project.layout
def layout(p, pose):                      # pose → [Inst(instance name, part name, 4x4 matrix, group)]
    return [Inst("FL_hip", "servo", T(100, 40, 0) @ Ry(pose["FL"][1]), "FL"), ...]

project.poses = {"stand": {...}, "crouch": {...}}       # every part is checked against every other part in every pose
project.pose_ignore = [("servo", "servo_plug")]          # pairs to skip (part, instance or group names)
project.pose_render = ["stand", "crouch"]                # poses to draw

@project.check("Balance")
def check_com(ctx):
    insts = ctx.layout("stand")
    m, com, _ = ctx.mass_properties(insts)
    hits = ctx.collisions(insts)          # custom checks can use the same (cached) collision computation
    return {"ok": ..., "summary": f"mass {m:.0f} g ..."}
```

### Vendor models and FEM (see `projects/humanoid` and `tests/mini`)

```python
from kenzu import Ref

@project.part(kind="purchased", mass_g=1420, ref=Ref("$KENZU_VENDOR/RS04.step", M=T(0, 0, -25) @ Rz(105)))
def rs04(p): ...                          # M maps vendor coordinates to part coordinates

project.ref_ignore = [("rs04", "cable_guide")]     # known, acceptable overlaps (a flexible cable, for example)
project.ref_against = ("brg", "frame")             # also check against purchased parts whose names start with these

@project.fem_cases
def fem(p):                               # part → (function returning attached metal bodies, or None, [(case, fixed nodes, [(loaded nodes, force N, moment N·m, point of application mm)])])
    root = lambda N, m: N[:, 0] < 0.5     # node coordinates N (n,3) and "node belongs to metal" m (n,) → selected or not
    tip = lambda N, m: N[:, 0] > 99.5
    return {"beam": (None, [("10 N at the tip", root, [(tip, (0, 0, -10), (0, 0, 0), (100, 0, 0))])])}

project.fem_material = dict(E=3200, nu=0.35, s_layer=49, s_plane=115)    # MPa
project.fem_min_sf = 2.0                  # with build --fem, a lower safety factor fails the build
```

The tests compare the FEM with the analytic cantilever beam: stress and deflection agree within 10 % (`tests/test_kenzu.py`).

### Pitfalls

- Write parts in **algebra mode** (`a + b`, `a - b`, `Pos(...) * shape`, `extrude(sketch, h)`).
  Calling helper functions inside `BuildPart`/`BuildSketch` `with` blocks can silently add intermediate shapes.
- `extrude(Plane.XZ * polygon, ...)` can extrude the wrong way depending on the polygon's winding.
  Give `dir=` explicitly, or use a helper that places the result by range (`slab_y` / `slab_x` in the quadruped project).
- Alternating dozens of unions and subtractions can break OCC booleans so the shape disappears.
  **Collect additions into `fuse(*adds)`, then subtractions into `cut(*cuts)`** (see `chassis` in the quadruped project).
- A cylinder side exactly tangent to another plane often leaves the mesh open. Offset it by 0.1 mm or cut clearly through.

## Workflow for an agent

1. Put every dimension in `project.param()`. Mark estimates and unmeasured values with `project.note()`.
2. Run `python -m kenzu build ...` and read the summary.
3. If something fails, read that part of `report.json` and **always look at the pictures** to find the cause.
   For collisions, `python -m kenzu view <project> <pose>` zooms in on the overlap.
4. Fix and rebuild. When everything passes and the pictures look as intended, hand over the STL/STEP files.
5. Find joint limits with `python -m kenzu rom`, then add poses at those limits so the checks keep covering them.
6. While working on one part, check it in seconds with `python -m kenzu part <project> <part> --img`, and run a full build at the end.
7. When the user measures real dimensions, try them with `--set`, then update the parameter defaults.

## Pass/fail criteria

`project.printer` (printing):
- `max_overhang_deg=50`: downward faces tilted further than this from vertical are examined (45° faces are not)
- `ok_overhang_mm=2.0`: unsupported distance up to this is fine
- `max_bridge_mm=15`: a horizontal span supported around most of its edge, or at two or more separate places, is a bridge if it is no longer than this
- `project.min_wall_mm=0.8`: thinner walls are reported
- `project.bed_margin=4`: margin subtracted from the bed width and depth (total)

Collisions:
- Touching (zero gap, zero overlap) is not a collision. Motion checks flag overlaps above 0.001 mm³, pose checks above 1 mm³.

## Bundled projects

Text in the bundled projects (part descriptions, notes, reports) is in Japanese.

### `projects/webcam_mount`
A twist-lock plug for the bottom of a webcam and a test gauge that reproduces the camera's socket.
No interference in 7 insertion states and 6 twist states; prints without supports (the gauge roof is an 11 mm bridge).

### `projects/quadruped`
A quadruped with a Raspberry Pi 4 and twelve STS3215 (12 V) servos, in the style of Stanford Pupper.
6 kinds / 15 printed parts (plus one test print; no inserts; the leg parts are shared by all four legs), purchased part outlines and keep-out zones for wiring and screw heads:
about 80 parts are checked in 18 poses, along with collisions during assembly insertion, balance, joint torque, layer strength, power and filament use.

### `projects/humanoid`
A 1.6 m, 27-DOF humanoid driven by 23 RobStride geared motors and 4 STS3215 servos.
Too large for one file, so `project.py` imports modules from `hum/` (purchased parts, shared joint parts, legs, torso, arms, head, screws, poses, checks, URDF).
Screws and pins are placed at their real lengths; about 270 parts are checked in 26 poses.
FEM load cases are in `hum/fem.py`. Includes a walking simulation (`tools/sim_check.py`), a bill of materials (`tools/make_bom.py`) and figures (`tools/figures.py`).
The RobStride vendor models are not included; put them in `$KENZU_VENDOR/views/` to enable `refcheck`.

## Changelog

### 0.2
- Incremental build (`.kenzu_cache/`). The humanoid (120 part kinds, 26 poses, 282 instances) builds without pictures in about 100 s the first time (0.1: about 200 s) and about 20 s afterwards, with results identical to the first build
- Pose collision checks no longer re-place both parts for every pair (the first build is about twice as fast too)
- Fixed sampling for the thin-wall check (the minimum thickness used to vary from build to build)
- Loading several projects in one process no longer mixes their modules
- New commands: `part`, `rom`, `refcheck`, `fem`, `clean`, `mcp`; `build --no-cache / --fem / --no-refs`
- FEM and vendor model checks moved from the humanoid tools into kenzu itself (`kenzu.fem`, `kenzu.ref`)
- `ctx.collisions(insts)` for custom checks, `p.get(name, default)` for parameters
- `pyproject.toml` (`pip install -e .` installs the `kenzu` command) and tests (`tests/`, including the analytic cantilever comparison)
- Exporter plugins (`kenzu.exporters`); viewer-specific scene output moved out of the core
- English README

## Possible next steps

A library of standard parts (screws, nuts), a 3MF exporter, automatic collision shapes (convex decomposition),
parallel pose collision checks (single core today), English messages and reports.

## License

MIT (see `LICENSE`). Dependencies such as build123d (Apache-2.0) and Open CASCADE (LGPL-2.1, through OCP) are installed separately and keep their own licenses.
Vendor CAD models (for example RobStride motors) are not included; download them from the maker and put them under `$KENZU_VENDOR`.
