"""Winding number of a map F: R^2 -> R^2 around a rectangle: does a root exist inside?

`winding_number` walks once around the rectangle center +- half_widths and adds up the turning angle of F. The result is the
signed number of roots inside: nonzero proves a root exists, zero proves nothing (roots of opposite sign cancel).
F must be defined and nonzero on the whole boundary. Used by `root_search` on the matching equations (see `make_matching_equations`).
"""
import math
from dataclasses import dataclass

import numpy as np

MAX_TURN = math.pi / 2   # a boundary step that turns F by more than this is split
MAX_DEPTH = 14           # steps are split at most this many times (2**14 times finer than the start)


@dataclass
class Winding:
    number: float          # total turning angle / 2 pi; an integer if `reliable`
    reliable: bool         # False if a boundary step still turned too much after MAX_DEPTH splits
    min_norm: float        # smallest |F| seen on the boundary; tiny means a root sits on or near the boundary
    n_evaluations: int
    where_unreliable: tuple = None

    @property
    def winding(self):
        return int(round(self.number))

    def __str__(self):
        text = f"winding number {self.winding} (raw {self.number:+.4f}), min |F| on boundary {self.min_norm:.2e}, {self.n_evaluations} evaluations"
        if not self.reliable:
            text += f"; UNRELIABLE near {self.where_unreliable}"
        return text


class InfeasibleBoundary(Exception):
    """F is undefined (no shock wave, T_m or v outside the physical range, ...) at a boundary point."""


def _boundary_point(t, center, half_widths):
    """Point on the rectangle for t in [0, 4): counterclockwise, starting at the lower right corner."""
    cx, cy = center
    hx, hy = half_widths
    side, s = int(t) % 4, t - int(t)
    if side == 0:
        return cx + hx, cy - hy + 2 * hy * s
    if side == 1:
        return cx + hx - 2 * hx * s, cy + hy
    if side == 2:
        return cx - hx, cy + hy - 2 * hy * s
    return cx - hx + 2 * hx * s, cy - hy


def winding_number(F, center, half_widths, n_samples=200) -> Winding:
    """Winding number of the map F: R^2 -> R^2 around the rectangle center +- half_widths.

    F(x, y) returns a pair, or raises / returns NaN where it is undefined (-> InfeasibleBoundary).
    n_samples is the starting number of boundary points; steps that turn F too much are split.
    """
    cache = {}

    def angle(t):
        if t not in cache:
            try:
                f = F(*_boundary_point(t, center, half_widths))
            except Exception as error:
                raise InfeasibleBoundary(f"F failed at {_boundary_point(t, center, half_widths)}: {error!r}") from error
            if not np.all(np.isfinite(f)):
                raise InfeasibleBoundary(f"F = {f} at {_boundary_point(t, center, half_widths)}")
            cache[t] = (math.atan2(f[1], f[0]), math.hypot(*f))
        return cache[t][0]

    def turn(a, b):
        return (angle(b) - angle(a) + math.pi) % (2 * math.pi) - math.pi

    total, unreliable = 0.0, None
    stack = [(4 * i / n_samples, 4 * (i + 1) / n_samples, 0) for i in reversed(range(n_samples))]
    while stack:
        a, b, depth = stack.pop()
        delta = turn(a, b)
        if abs(delta) > MAX_TURN and depth < MAX_DEPTH:
            m = 0.5 * (a + b)
            stack.extend([(m, b, depth + 1), (a, m, depth + 1)])
            continue
        if abs(delta) > MAX_TURN and unreliable is None:
            unreliable = _boundary_point(0.5 * (a + b), center, half_widths)
        total += delta
    return Winding(total / (2 * math.pi), unreliable is None, min(n for _, n in cache.values()), len(cache), unreliable)
