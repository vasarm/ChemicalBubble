"""Scan the wall velocity at fixed alpha, picking the profile type from the borders:

    deflagration  v_w < cs_m
    hybrid        cs_m < v_w < v_J
    detonation    v_w > v_J

cs_m depends on the state behind the wall, so it is not known before solving: try a deflagration first and switch to a
hybrid when the deflagration is not physical (v_w above its cs_m). Each point is checked with `physical_validity`.

    python examples/scan_wall_velocity.py    # writes examples/scan_wall_velocity.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chemicalbubble import BubbleSolver, EoSMassive, EoSMassless, EoSSystem, jouguet_velocity

system = EoSSystem(EoSMassive(mass=1.0, gstar=0), EoSMassless(gstar=0))
solver = BubbleSolver(system)
T_n = 1.0
dV = 0.1 * system.eos_p.rho(T_n, 0.0)
v_J = jouguet_velocity(system, dV, T_n)

rows = []
for v_w in np.linspace(0.2, 0.98, 40):
    if v_w > v_J:
        s = solver.solve("detonation", dV, v_w, T_n)
    else:
        s = solver.solve("deflagration", dV, v_w, T_n)
        if s.physical_validity != "physical":
            s = solver.solve("hybrid", dV, v_w, T_n)
    rows.append(s)
    print(f"v_w = {v_w:.3f}  {s.kind:12s} T_m/T_n = {s.T_m / T_n:.4f}  mu_m/T_n = {s.mu_m / T_n:+.4f}  "
          f"error = {s.error:.0e}  {s.physical_validity}")

ok = [s for s in rows if s.physical_validity == "physical" and s.error < 1e-7]   # converged and in range
fig, ax = plt.subplots(figsize=(5, 3.5))
for kind, marker in (("deflagration", "o"), ("hybrid", "s"), ("detonation", "^")):
    pts = [s for s in ok if s.kind == kind]
    ax.plot([s.v_w for s in pts], [s.T_m / T_n for s in pts], marker, ms=4, label=kind)
ax.axvline(v_J, ls="--", c="grey", lw=0.8)
ax.set_xlabel("$v_w$")
ax.set_ylabel("$T_m/T_n$")
ax.legend()
fig.tight_layout()
out = Path(__file__).with_name("scan_wall_velocity.png")
fig.savefig(out, dpi=150)
print(f"v_J = {v_J:.4f}; wrote {out}")
