"""Plot the fluid profile v(xi), T(xi), mu(xi) of a hybrid, xi = r/t, from the bubble centre to xi = 1.

    python examples/plot_profile.py          # writes examples/profile_hybrid.png
"""
from pathlib import Path

import matplotlib.pyplot as plt

from chemicalbubble import BubbleSolver, EoSMassive, EoSMassless, EoSSystem

system = EoSSystem(EoSMassive(mass=1.0, gstar=0), EoSMassless(gstar=0))
solver = BubbleSolver(system)
T_n = 1.0
dV = 0.1 * system.eos_p.rho(T_n, 0.0)

solution = solver.solve("hybrid", dV, v_w=0.65, T_n=T_n, number_conservation=True)
xi, v, T, mu = solver.profile(solution, normalize=True)   # T and mu in units of T_n

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(5, 7))
for ax, y, label in zip(axes, (v, T, mu), ("$v$", "$T/T_n$", r"$\mu/T_n$")):
    ax.plot(xi, y)
    ax.axvline(solution.v_w, ls="--", c="grey", lw=0.8)       # bubble wall
    ax.axvline(solution.xi_sh, ls=":", c="grey", lw=0.8)      # shock wave
    ax.set_ylabel(label)
axes[-1].set_xlabel(r"$\xi = r/t$")
axes[-1].set_xlim(0.4, 1.0)
axes[0].set_title(f"hybrid, $v_w$ = {solution.v_w}, $\\alpha$ = {solution.alpha:.2f}")
fig.tight_layout()

out = Path(__file__).with_name("profile_hybrid.png")
fig.savefig(out, dpi=150)
print(f"wrote {out}")
