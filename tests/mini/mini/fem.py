from .base import project

F = 10.0          # N


@project.fem_cases
def cases(p):
    root = lambda N, m: N[:, 0] < 0.5
    tip = lambda N, m: N[:, 0] > 99.5
    return {"beam": (None, [("先端に 10 N", root, [(tip, (0, 0, -F), (0, 0, 0), (100, 0, 0))])])}
