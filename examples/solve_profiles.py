"""Solve one deflagration, one hybrid and one detonation and print the fluid state on both sides of the wall.

Behind the wall (broken vacuum, subscript m) the fluid particles have mass m = 1; ahead of it (symmetric vacuum,
subscript p) they are massless. The particle number is conserved, so the fluid carries a chemical potential mu.
Units: everything in units of the particle mass.

    python examples/solve_profiles.py
"""
from chemicalbubble import BubbleSolver, EoSMassive, EoSMassless, EoSSystem, jouguet_velocity, sound_speed_behind_wall

system = EoSSystem(EoSMassive(mass=1.0, gstar=0), EoSMassless(gstar=0))   # (broken vacuum, symmetric vacuum)
solver = BubbleSolver(system)

T_n, mu_n = 1.0, 0.0                       # temperature and chemical potential far ahead of the wall
dV = 0.1 * system.eos_p.rho(T_n, mu_n)     # vacuum energy difference: alpha = 0.1

print(f"Jouguet velocity v_J = {jouguet_velocity(system, dV, T_n, mu_n):.4f}\n")

for kind, v_w in [("deflagration", 0.4), ("hybrid", 0.65), ("detonation", 0.95)]:
    s = solver.solve(kind, dV, v_w, T_n, mu_n, number_conservation=True)
    print(f"{kind} at v_w = {v_w}")
    print(f"  behind the wall:  v_m = {s.v_m:.4f}  T_m = {s.T_m:.4f}  mu_m = {s.mu_m:.4f}")
    print(f"  ahead of it:      v_p = {s.v_p:.4f}  T_p = {s.T_p:.4f}  mu_p = {s.mu_p:.4f}")
    if s.xi_sh is not None:
        print(f"  shock wave at xi_sh = {s.xi_sh:.4f}")
    print(f"  cs_m = {sound_speed_behind_wall(system, s):.4f}, error = {s.error:.1e}, {s.physical_validity}\n")
