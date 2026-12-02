"""Guards against runaway recursion, T = 0 evaluations and aborted solves; checks the winding number, the refinement and the root search."""
import pytest

from chemicalbubble.eos import EoSMassive, EoSMassless, EoSSystem
from chemicalbubble.solvers.profiles.base import T_MIN
from chemicalbubble.solvers.profiles.deflagration import Deflagration
from chemicalbubble.solvers.roots.make_matching_equations import make_matching_equations
from chemicalbubble.solvers.roots.winding import InfeasibleBoundary, winding_number


@pytest.fixture
def system():
    return EoSSystem(EoSMassive(1, 0, heat_bath=False), EoSMassless(0, heat_bath=False))


def make_deflagration(system, bounds=None):
    return Deflagration(system, dV=0.05 * system.eos_p.rho(0.63, 0), v_w=0.3, T_n=0.63, mu_n=0,
                        number_conservation=True, bounds=bounds)


def test_initial_v_p_guess_terminates_without_valid_v_p(system, monkeypatch):
    """No halved v_p gives a positive T_m: return the smallest instead of recursing to RecursionError."""
    profile_solver = make_deflagration(system)
    monkeypatch.setattr(profile_solver, "_analytic_T_m", lambda v_p, T_p, mu_p: (-1.0, 1.0, 1.0))
    v_p = profile_solver.initial_v_p_guess(0.15)
    assert 0 < v_p < 0.15 / 2**9


def test_default_temperature_bounds_exclude_zero(system):
    profile_solver = make_deflagration(system)
    assert profile_solver.bounds["T-"][0] == T_MIN > 0
    assert profile_solver.bounds["T+"][0] == T_MIN
    assert make_deflagration(system, {"T-": [0.5, 3]}).bounds["T-"] == [0.5, 3]


def test_winding_number_counts_roots_of_a_known_map():
    square = lambda x, y: (x * x - y * y, 2 * x * y)  # z**2: a double root at 0
    assert winding_number(square, (0, 0), (1, 1)).winding == 2
    assert winding_number(lambda x, y: (x - 0.3, y + 0.2), (0, 0), (1, 1)).winding == 1
    assert winding_number(lambda x, y: (x - 0.3, y + 0.2), (3, 3), (1, 1)).winding == 0
    with pytest.raises(InfeasibleBoundary):
        winding_number(lambda x, y: (float("nan"), 0.0), (0, 0), (1, 1))


def test_winding_number_around_a_solved_bubble_wall(system):
    from chemicalbubble import BubbleSolver
    dV = 0.5 * system.eos_p.rho(1.0, 0)
    solution = BubbleSolver(system).solve("deflagration", dV, 0.6, 1.0, number_conservation=False)
    assert solution.error < 1e-9
    F = make_matching_equations(system, "deflagration", dV, 0.6, 1.0, 0.0, number_conservation=False)
    v_free, T_m = solution.v_p, solution.T_m
    assert abs(winding_number(F, (v_free, T_m), (0.02, 0.05)).winding) == 1
    assert winding_number(F, (v_free, 0.3 * T_m), (0.02, 0.05)).winding == 0


@pytest.mark.parametrize("kind, v_w, nc", [("deflagration", 0.6, False), ("deflagration", 0.3, True), ("detonation", 0.9, False)])
def test_refine_gives_an_exact_root_on_the_same_branch(system, kind, v_w, nc):
    from chemicalbubble import BubbleSolver
    solver = BubbleSolver(system)
    dV = 0.1 * system.eos_p.rho(1.0, 0)
    plain = solver.solve(kind, dV, v_w, 1.0, number_conservation=nc, refine_root=False)
    refined = solver.solve(kind, dV, v_w, 1.0, number_conservation=nc)
    assert refined.error <= plain.error
    assert refined.error < 1e-20 and refined.refine_status == "refined"
    assert refined.T_m == pytest.approx(plain.T_m, rel=1e-3)
    assert refined.v_m == pytest.approx(plain.v_m, rel=1e-3)


def test_refine_uses_a_far_root_and_flags_it(system):
    from chemicalbubble import BubbleSolver
    from chemicalbubble.solvers.roots.refine import refine
    dV = 0.1 * system.eos_p.rho(1.0, 0)
    solution = BubbleSolver(system).solve("deflagration", dV, 0.6, 1.0, number_conservation=False, refine_root=False)
    near = refine(system, solution)
    far = refine(system, solution, far=0.0)
    assert near.refine_status == "refined" and far.refine_status == "refined_far_from_start"
    assert far.error < 1e-20 and far.T_m == near.T_m


def test_refine_skips_heat_bath_with_number_conservation():
    from chemicalbubble import BubbleSolver
    from chemicalbubble.solvers.roots.refine import refine
    system = EoSSystem(EoSMassive(1, 100, heat_bath=True), EoSMassless(100, heat_bath=True))
    solution = BubbleSolver(system).solve("deflagration", 0.1 * system.eos_p.rho(1.0, 0), 0.3, 1.0)
    kept = refine(system, solution)
    assert kept.refine_status == "not_available" and kept.T_m == solution.T_m


def test_refine_treats_nan_mu_n_of_scan_rows_as_no_chemical_potential(system):
    """Scan tables hold NaN for mu_n without number conservation; it must not poison the matching equations."""
    from dataclasses import replace
    from chemicalbubble import BubbleSolver
    from chemicalbubble.solvers.roots.refine import refine
    dV = 0.1 * system.eos_p.rho(1.0, 0)
    solution = BubbleSolver(system).solve("detonation", dV, 0.9, 1.0, number_conservation=False)
    row = replace(solution, mu_n=float("nan"), error=1e-9)
    assert refine(system, row).refine_status == "refined"


def test_solve_finds_the_root_the_minimiser_stalls_on(system):
    """Same point as the fallback test above, through BubbleSolver.solve(find_root=True)."""
    from chemicalbubble import BubbleSolver
    T_n = 0.811137584
    dV = 0.05 * system.eos_p.rho(T_n, 0)
    bounds = {"mu-": [-100, 100], "T-": [0.01, 200]}
    solver = BubbleSolver(system)
    stalled = solver.solve("detonation", dV, 0.62, T_n, number_conservation=True, bounds=bounds, refine_root=False)
    assert stalled.error > 1e-7 and stalled.method == "minimiser" and stalled.winding_status is None
    found = solver.solve("detonation", dV, 0.62, T_n, number_conservation=True, bounds=bounds, refine_root=False,
                         find_root=True)
    assert found.error < 1e-20 and found.method == "root search" and found.winding_status == "root_found"
    assert found.T_m == pytest.approx(0.70488, abs=1e-4)


def test_solve_does_not_search_when_the_minimiser_converged(system):
    from chemicalbubble import BubbleSolver
    dV = 0.5 * system.eos_p.rho(1.0, 0)
    solution = BubbleSolver(system).solve("deflagration", dV, 0.6, 1.0, number_conservation=False, find_root=True)
    assert solution.method != "root search" and solution.winding_status is None


def test_refine_status_reports_a_solve_without_refine_and_an_already_exact_one(system):
    from chemicalbubble import BubbleSolver
    from chemicalbubble.solvers.roots.refine import refine
    dV = 0.1 * system.eos_p.rho(1.0, 0)
    solver = BubbleSolver(system)
    assert solver.solve("deflagration", dV, 0.6, 1.0, number_conservation=False, refine_root=False).refine_status is None
    exact = solver.solve("deflagration", dV, 0.6, 1.0, number_conservation=False)
    assert refine(system, exact).refine_status == "no_improvement"


def test_trial_points_without_shock_wave_do_not_abort_the_solve(system):
    """The optimiser visits states with no shock wave; the solve carries on and returns a Solution.

    For this weak transition there is no deflagration solution, so the error stays large.
    """
    from chemicalbubble import BubbleSolver
    solution = BubbleSolver(system).solve("deflagration", dV=0.001, v_w=0.4, T_n=0.5, number_conservation=False)
    assert solution.error > 1e-8


def test_weak_shock_counts_as_a_shock_wave(system):
    """For a small wall velocity the shock only reaches xi = cs asymptotically.

    Without accepting the end of the integration as the shock, the initial v_p guess recursed until RecursionError.
    """
    from chemicalbubble import BubbleSolver
    dV = 0.05 * system.eos_p.rho(0.63, 0)
    solution = BubbleSolver(system).solve("deflagration", dV=dV, v_w=0.01, T_n=0.63, number_conservation=False,
                                          bounds={"T-": [0.3355950645512471, 3.15]})
    assert solution.error < 1e-8
