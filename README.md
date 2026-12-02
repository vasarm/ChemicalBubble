# ChemicalBubble

[![tests](https://github.com/OWNER/ChemicalBubble/actions/workflows/tests.yml/badge.svg)](https://github.com/OWNER/ChemicalBubble/actions/workflows/tests.yml)

Stationary hydrodynamics of a first-order phase-transition bubble wall in a fluid with a **chemical potential**.
`chemicalbubble` solves the self-similar fluid profiles (deflagrations, hybrids and detonations) around a wall moving at
constant velocity, for equations of state `p(T, mu)` with and without conservation of the particle number.

The code accompanies a paper; the reference will be added here once it is on arXiv.

## Install

Python 3.12 or newer.

```sh
pip install git+https://github.com/OWNER/ChemicalBubble.git
```

or, to run the examples and tests from a clone, with [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/OWNER/ChemicalBubble.git
cd ChemicalBubble
uv sync
uv run pytest
uv run python examples/solve_profiles.py
```

## Quickstart

```python
from chemicalbubble import BubbleSolver, EoSMassive, EoSMassless, EoSSystem

# broken vacuum (behind the wall): particles of mass 1; symmetric vacuum (ahead of it): massless
system = EoSSystem(EoSMassive(mass=1.0, gstar=0), EoSMassless(gstar=0))
solver = BubbleSolver(system)

T_n = 1.0
dV = 0.1 * system.eos_p.rho(T_n, 0.0)          # alpha = dV / rho_p(T_n, mu_n) = 0.1

s = solver.solve("deflagration", dV, v_w=0.4, T_n=T_n, mu_n=0.0, number_conservation=True)
print(s.T_m, s.mu_m, s.xi_sh, s.error, s.physical_validity)

xi, v, T, mu = solver.profile(s)              # the profile through the whole bubble, xi = r/t
```

## Examples

| Script | Shows |
|---|---|
| [`examples/solve_profiles.py`](examples/solve_profiles.py) | one deflagration, hybrid and detonation with number conservation; the Jouguet velocity |
| [`examples/plot_profile.py`](examples/plot_profile.py) | plot `v`, `T`, `mu` against `xi` for a hybrid |
| [`examples/scan_wall_velocity.py`](examples/scan_wall_velocity.py) | a scan in `v_w`, choosing the profile type from the borders `cs_m` and `v_J` |
| [`examples/custom_eos.py`](examples/custom_eos.py) | the constant-sound-speed template EoS, Bose-Einstein and Fermi-Dirac gases, and how to write your own EoS |

## Terms

| Term | Meaning |
|---|---|
| broken vacuum, `m` | the phase behind the wall, inside the bubble |
| symmetric vacuum, `p` | the phase ahead of the wall, outside the bubble |
| `v_w`, `T_n`, `mu_n` | wall velocity; temperature and chemical potential far ahead of the wall |
| `dV`, `alpha` | vacuum energy difference between the phases; `alpha = dV / rho_p(T_n, mu_n)` |
| number conservation | whether the particle number current is conserved across the wall and in the fluid; with it the fluid carries a chemical potential `mu` |
| heat bath | radiation with `gstar` degrees of freedom coexisting with the fluid species in a phase |
| Boltzmann EoS | an EoS with Maxwell-Jüttner statistics (`EoSMassless`, `EoSMassive`); the solvers have closed forms for these |
| matching equations | conservation of energy flux (ME1), momentum flux (ME2) and, with number conservation, particle-number flux (ME3) across the wall |
| profile | the fluid state `(v, T, mu)` as a function of `xi = r/t`: a deflagration (shock wave ahead of the wall), a detonation (rarefaction wave behind it) or a hybrid (both) |
| `xi_sh` | position of the shock wave; `v_sh`, `T_sh`, `mu_sh` the fluid state at it |
| `cs_m` | sound speed in the broken vacuum at the state behind the wall |
| Jouguet velocity `v_J` | the smallest wall velocity of a detonation; there the fluid behind the wall moves at `cs_m` |
| physical validity | whether a solution lies in the range of its type: deflagration `v_w < cs_m`, hybrid `cs_m < v_w < v_J`, detonation `v_w > v_J` |

The velocities `v_m`, `v_p` of a `Solution` are in the wall frame.

## What `BubbleSolver.solve` does

`solve(kind, dV, v_w, T_n, mu_n=0, *, number_conservation=True, use_constraints=True, bounds=None, refine_root=True, find_root=False)`
returns a `Solution`:

1. The profile solver of `kind` minimises the error of the matching equations (`method = "minimiser"`).
2. With `refine_root`, the result is refined to an exact root of the matching equations next to it (`method = "refine"`).
3. With `find_root`, and only if the error is still large, a winding-number search looks for an exact root
   (`method = "root search"`). This costs seconds per point.
4. `physical_validity` checks the result against the wall-velocity range of its kind.

The solution is returned whatever the outcome; check `error` and the status fields:

| Field | Says | Values |
|---|---|---|
| `method` | which stage produced the numbers | `minimiser`, `refine`, `root search` |
| `refine_status` | whether the refinement worked; `None` if it did not run | `refined`, `refined_far_from_start` (root far from the minimiser's point: check these), `not_available` (heat bath with number conservation), `not_converged`, `unphysical`, `no_improvement`, `failed` |
| `winding_status` | outcome of the root search; `None` if it did not run | `root_found`, `root_not_converged`, `undecided_not_converged`, `no_root`, `not_available` |
| `physical_validity` | whether `v_w` is in the range of the kind | `physical`, `deflagration_above_cs`, `hybrid_below_cs`, `detonation_below_cs`, `not_available` |

The Jouguet velocity is not compared by default (one `jouguet_velocity` call takes 0.02 to 0.3 s);
`chemicalbubble.solvers.physical_validity.physical_validity(system, solution, jouguet=True)` adds the comparison
(`hybrid_above_jouguet`, `detonation_below_jouguet`).

`Solution.to_dict()` and `Solution.from_dict()` convert to and from a flat dictionary, one row of a table of solutions.

## Citing

If you use this code, please cite the accompanying paper (reference to be added).

## License

MIT, see [LICENSE](LICENSE).
