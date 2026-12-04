"""Root search for the matching equations when the minimiser does not converge.

`search_root` tiles the (v_free, log T_m) plane, classifies the boxes by the winding number of the matching equations (see
`make_matching_equations` for F and `winding` for the winding number) and refines the boxes that hold a root with a bounded least-squares
solve. See `find_roots_zoom` for the rules. The roots it returns are exact (max |F| < TOL), not near-misses.
"""
from dataclasses import replace

import numpy as np
import scipy as sc

from chemicalbubble.solvers.roots.make_matching_equations import make_matching_equations
from chemicalbubble.solvers.roots.winding import InfeasibleBoundary, winding_number

TOL = 1e-10          # |F| at a root; `solve` counts Error (total) = 0.5 |F|^2 < 1e-7 as converged
PENALTY = 1e3
T_LOW = 5e-3         # lowest T_m searched; w and rho underflow well below this for mass 1
TILES, LEVELS, ROOT_LEVELS = (4, 4), 3, 3   # 4x4 tiling per level, mixed boxes zoomed to level 3, root boxes up to 3 times


def _safe(F):
    def wrapped(z):
        try:
            f = F(z[0], z[1])
            return np.nan_to_num(np.asarray(f, float), nan=PENALTY, posinf=PENALTY, neginf=-PENALTY)
        except Exception:
            return np.full(2, PENALTY)
    return wrapped


def find_roots_zoom(F, v_range, T_range, tiles=(4, 4), levels=3, root_levels=1, n_samples=24, tol=None, stats=None):
    """Winding-number search in two phases: first the boxes with a root, then the boxes that may hide one.

    Level 1 tiles the search box (v_free by log T_m) into `tiles`; a box is zoomed by tiling it again. Every box is classified:
      - no physical point among its corners and edge midpoints (F.physical): dropped;
      - nonzero or unreliable winding number: a root is (probably) inside, the box is "resolved" (below);
      - winding 0 or infeasible boundary, with some of those points physical and some not ("mixed"): a physical and an
        unphysical root may cancel there; kept for phase 2;
      - winding 0 with all points physical: dropped.
    Phase 1: every nonzero box is resolved: a least-squares solve confined to the box (from its centre) is tried first; a box
    where it does not converge is zoomed into, at most `root_levels` times, following its nonzero sub-boxes (0 = never zoom).
    A physical root ends the search; an unphysical root resolves the box; no convergence leaves it unconverged.
    Phase 2 (no physical root yet): the mixed boxes are zoomed level by level up to `levels` (levels=3 makes the boxes
    1/tiles**3 of the range); a nonzero box met on the way is resolved as in phase 1, a mixed one is zoomed on.
    `stats` receives the counts of boxes per outcome, "resolved_unphysical", "unconverged" (nonzero boxes whose refinement failed),
    "left_mixed" (mixed boxes left after the last level), "found_in" ("phase 1" / "phase 2"), "found_level" and "status"
    ("root_found", "root_not_converged", "undecided_not_converged" or "no_root").
    """
    tol = TOL if tol is None else tol
    F_logT = lambda v_free, logT: F(v_free, np.exp(logT))
    logT_range = (np.log(T_range[0]), np.log(T_range[1]))
    stats = {} if stats is None else stats
    f = _safe(F)

    def count(key):
        stats[key] = stats.get(key, 0) + 1

    def tile(box):
        v_center, logT_center, v_half, logT_half = box
        return [(v_center - v_half + (2 * i + 1) * v_half / tiles[0], logT_center - logT_half + (2 * j + 1) * logT_half / tiles[1], v_half / tiles[0], logT_half / tiles[1])
                for i in range(tiles[0]) for j in range(tiles[1])]

    def classify(box):
        v_center, logT_center, v_half, logT_half = box
        phys = [F.physical(v_center + dv * v_half, np.exp(logT_center + dlogT * logT_half)) for dv in (-1, 0, 1) for dlogT in (-1, 0, 1) if dv or dlogT]
        if not any(phys):
            count("unphysical")
            return "dropped"
        try:
            w = winding_number(F_logT, box[:2], box[2:], n_samples)
            outcome = "zero" if w.reliable and w.winding == 0 else "nonzero" if w.winding != 0 else "unreliable"
        except InfeasibleBoundary:
            outcome = "infeasible"
        count(outcome)
        if outcome in ("nonzero", "unreliable"):
            return "root"
        if outcome == "zero" and all(phys):
            return "dropped"
        return "mixed"

    def refine_box(box):
        v_center, logT_center, v_half, logT_half = box
        g = lambda z: f([z[0], np.exp(z[1])])
        try:
            sol = sc.optimize.least_squares(g, [v_center, logT_center], bounds=([v_center - v_half, logT_center - logT_half], [v_center + v_half, logT_center + logT_half]), method="trf",
                                            xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=100)
        except Exception:
            return None
        v_free, T_m = sol.x[0], float(np.exp(sol.x[1]))
        return (v_free, T_m) if np.max(np.abs(f([v_free, T_m]))) < tol else None

    def resolve(box):
        """Physical root of a nonzero box, or None. Refine first; boxes whose refinement does not converge are zoomed into
        (their nonzero sub-boxes), up to root_levels times."""
        current = [box]
        for depth in range(root_levels + 1):
            retry = []
            for b in current:
                root = refine_box(b)
                if root is None:
                    retry.append(b)
                elif F.physical(*root):
                    return root
                else:
                    count("resolved_unphysical")
            current = [] if depth == root_levels else [c for b in retry for c in tile(b) if classify(c) == "root"]
            if not current:
                stats["unconverged"] = stats.get("unconverged", 0) + len(retry)
                break
        return None

    def done(root, phase, level):
        stats.update(found_in=phase, found_level=level, status="root_found")
        return [root]

    whole = ((v_range[0] + v_range[1]) / 2, (logT_range[0] + logT_range[1]) / 2, (v_range[1] - v_range[0]) / 2,
             (logT_range[1] - logT_range[0]) / 2)
    kinds = [(box, classify(box)) for box in tile(whole)]
    for box, kind in kinds:
        if kind == "root":
            root = resolve(box)
            if root:
                return done(root, "phase 1", 1)
    mixed = [box for box, kind in kinds if kind == "mixed"]
    for level in range(2, levels + 1):
        smaller = []
        for box in mixed:
            for child in tile(box):
                kind = classify(child)
                if kind == "root":
                    root = resolve(child)
                    if root:
                        return done(root, "phase 2", level)
                elif kind == "mixed":
                    smaller.append(child)
        mixed = smaller
    stats["left_mixed"] = len(mixed)
    stats["status"] = ("root_not_converged" if stats.get("unconverged") else
                       "undecided_not_converged" if mixed else "no_root")
    return []


def search_ranges(kind, v_w, T_n, number_conservation):
    """Search box (v_free range, T_m range); see `make_matching_equations` for v_free."""
    v_max = min(v_w, 1 / (3 * v_w)) * 0.999 if kind == "hybrid" and number_conservation else v_w
    return (1e-3, v_max), (T_LOW, max(80, 5 * T_n))


def search_root(system, kind, dV, v_w, T_n, mu_n=0.0, number_conservation=True):
    """Exact solution found by the winding-number root search, and the search statistics.

    Returns (solution or None, stats); stats["status"] is "root_found", "root_not_converged", "undecided_not_converged",
    "no_root" (see `find_roots_zoom`) or "not_available" (heat bath with number conservation: `make_matching_equations` is not defined).
    """
    try:
        F = make_matching_equations(system, kind, dV, v_w, T_n, mu_n, number_conservation)
    except NotImplementedError:
        return None, {"status": "not_available"}
    v_range, T_range = search_ranges(kind, v_w, T_n, number_conservation)
    stats = {}
    try:
        roots = find_roots_zoom(F, v_range, T_range, tiles=TILES, levels=LEVELS, root_levels=ROOT_LEVELS, stats=stats)
    except Exception:
        return None, {"status": "undecided_not_converged"}
    best = None
    for v_free, T_m in roots:
        F(v_free, T_m)  # leaves the state at this root in F.profile_solver.result
        solution = replace(F.profile_solver.finish(), method="root search")
        if best is None or solution.error < best.error:
            best = solution
    return best, stats
