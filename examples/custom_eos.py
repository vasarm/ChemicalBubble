"""Use other equations of state.

1. `EoSTemplate`: the constant-sound-speed ("nu-mu") model p = a T^nu exp(mu/T) - eps with c_s^2 = 1/(nu - 1).
   `EoSTemplate.matched(eos, T)` builds the template that agrees with `eos` at temperature T (p, e and c_s^2); comparing
   the two shows what the temperature dependence of c_s does.
2. `EoSQuantumMassless` / `EoSQuantumMassive`: ideal gases with Bose-Einstein (sigma = +1) or Fermi-Dirac (sigma = -1)
   statistics, instead of the Maxwell-Juttner statistics of `EoSMassless` / `EoSMassive`.

Your own EoS: subclass `chemicalbubble.EoS` and implement p, rho, w, n, their first derivatives in T and mu (pT, pMu,
rhoT, rhoMu, wT, wMu, nT, nMu), the second derivatives pTT, pTMu, pMuMu, and cs2. `EoSTemplate` in
`chemicalbubble/eos/template.py` is a short complete example. Set `boltzmann = False` unless your EoS has
w(T, mu) = exp(mu/T) w(T, 0); the solvers then solve the matching equations numerically.

    python examples/custom_eos.py
"""
from chemicalbubble import BubbleSolver, EoSMassive, EoSMassless, EoSQuantumMassive, EoSQuantumMassless, EoSSystem, EoSTemplate

T_n = 1.0
massive, outside = EoSMassive(mass=1.0, gstar=0), EoSMassless(gstar=0)
template = EoSTemplate.matched(massive, T_n)    # constant c_s, same p, e and c_s^2 as `massive` at T_n
dV = 0.1 * outside.rho(T_n, 0.0)

print("Massive EoS behind the wall vs its constant-c_s template; alpha = 0.1, no number conservation")
print(f"  c_s^2 behind the wall at T_n: {template.cs2(T_n, 0.0):.4f}")
for kind, v_w in [("deflagration", 0.4), ("hybrid", 0.65), ("detonation", 0.95)]:
    for name, eos_m in (("massive", massive), ("template", template)):
        s = BubbleSolver(EoSSystem(eos_m, outside)).solve(kind, dV, v_w, T_n, number_conservation=False)
        print(f"  {kind:12s} {name:8s}  v_m = {s.v_m:.4f}  T_m = {s.T_m:.4f}  error = {s.error:.0e}")

print("\nDeflagrations at v_w = 0.4, alpha = 0.1, with number conservation")
for sigma, name in ((+1, "Bose-Einstein"), (-1, "Fermi-Dirac")):
    system = EoSSystem(EoSQuantumMassive(mass=1.0, sigma=sigma), EoSQuantumMassless(sigma=sigma))
    dV = 0.1 * system.eos_p.rho(T_n, 0.0)
    s = BubbleSolver(system).solve("deflagration", dV, 0.4, T_n, number_conservation=True)
    print(f"  {name:13s}  T_m = {s.T_m:.4f}  mu_m = {s.mu_m:+.4f}  xi_sh = {s.xi_sh:.4f}  error = {s.error:.0e}  "
          f"{s.physical_validity}")
