"""Solution.physical_validity: deflagration v_w < cs_m, hybrid v_w > cs_m, detonation cs_m < v_m <= v_w."""
from dataclasses import replace

import pytest

from chemicalbubble import BubbleSolver
from chemicalbubble.eos import EoSMassive, EoSMassless, EoSSystem
from chemicalbubble.solvers import physical_validity as module
from chemicalbubble.solvers.physical_validity import physical_validity, sound_speed_behind_wall


@pytest.fixture(scope="module")
def solver():
    return BubbleSolver(EoSSystem(EoSMassive(1, 0, heat_bath=False), EoSMassless(0, heat_bath=False)))


def solve(solver, kind, v_w, number_conservation=True):
    dV = 0.05 * solver.system.eos_p.rho(1.0, 0.0)
    return solver.solve(kind, dV, v_w, 1.0, 0.0, number_conservation=number_conservation)


@pytest.mark.parametrize("kind, v_w, expected", [
    ("deflagration", 0.4, "physical"),
    ("deflagration", 0.7, "deflagration_above_cs"),
    ("hybrid", 0.5, "hybrid_below_cs"),
    ("hybrid", 0.65, "physical"),
    ("detonation", 0.9, "physical"),
])
def test_solve_sets_physical_validity(solver, kind, v_w, expected):
    assert solve(solver, kind, v_w).physical_validity == expected


def test_boundary_belongs_to_both_branches(solver):
    s = solve(solver, "hybrid", 0.65)
    cs = sound_speed_behind_wall(solver.system, s)
    assert physical_validity(solver.system, replace(s, v_w=cs)) == "physical"
    assert physical_validity(solver.system, replace(s, kind="deflagration", v_w=cs)) == "physical"


def test_missing_state_is_not_available(solver):
    s = solve(solver, "hybrid", 0.65)
    assert physical_validity(solver.system, replace(s, T_m=None)) == "not_available"


def test_strong_detonation_is_below_cs(solver):
    s = solve(solver, "detonation", 0.9)
    cs = sound_speed_behind_wall(solver.system, s)
    assert s.v_m > cs
    assert physical_validity(solver.system, replace(s, v_m=cs)) == "physical"  # the Jouguet detonation
    assert physical_validity(solver.system, replace(s, v_m=cs - 0.01)) == "detonation_below_cs"


def test_detonation_with_inward_flow_is_rejected(solver):
    s = solve(solver, "detonation", 0.9)
    assert s.v_m < s.v_w
    assert physical_validity(solver.system, replace(s, v_m=s.v_w)) == "physical"  # fluid at rest behind the wall
    assert physical_validity(solver.system, replace(s, v_m=s.v_w + 0.01)) == "detonation_inward"


def test_jouguet_check_is_off_by_default_and_bounds_hybrids_and_detonations(solver, monkeypatch):
    s = solve(solver, "hybrid", 0.65)
    v_J = module._jouguet_velocity(solver.system, s.dV, s.T_n, 0.0, True)
    above = replace(s, v_w=v_J + 0.01)
    below = replace(s, kind="detonation", v_w=v_J - 0.01, v_m=(sound_speed_behind_wall(solver.system, s) + v_J - 0.01) / 2)   # cs_m < v_m < v_w
    assert physical_validity(solver.system, above) == "physical"  # not compared by default
    assert physical_validity(solver.system, below) == "physical"
    assert physical_validity(solver.system, replace(s, v_w=v_J), jouguet=True) == "physical"
    assert physical_validity(solver.system, above, jouguet=True) == "hybrid_above_jouguet"
    assert physical_validity(solver.system, below, jouguet=True) == "detonation_below_jouguet"
    monkeypatch.setattr(module, "_jouguet_velocity", lambda *args: float("nan"))
    assert physical_validity(solver.system, s, jouguet=True) == "jouguet_not_available"
    assert physical_validity(solver.system, replace(s, kind="deflagration", v_w=0.4), jouguet=True) == "physical"  # needs no v_J
