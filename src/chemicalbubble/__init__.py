"""Stationary bubble-wall hydrodynamics of a fluid with a chemical potential."""
from chemicalbubble.eos import (EoS, EoSMassive, EoSMassless, EoSQuantumMassive, EoSQuantumMassless, EoSSystem,
                                EoSTemplate)
from chemicalbubble.solvers import (BubbleSolver, Solution, jouguet_velocity, sound_speed_behind_wall)

__version__ = "0.1.0"

__all__ = ["EoS", "EoSMassive", "EoSMassless", "EoSQuantumMassive", "EoSQuantumMassless", "EoSSystem", "EoSTemplate",
           "BubbleSolver", "Solution", "jouguet_velocity", "sound_speed_behind_wall"]
