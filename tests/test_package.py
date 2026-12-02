from chemicalbubble.eos import EoS, EoSMassive, EoSMassless, EoSSystem
from chemicalbubble.solvers import BubbleSolver, Solution


def test_class_names_unchanged():
    for cls in (EoS, EoSMassive, EoSMassless, EoSSystem, BubbleSolver, Solution):
        assert cls.__name__ == cls.__qualname__
