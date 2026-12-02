import numpy as np

from chemicalbubble.eos import EoSMassive


def test_cs2_accepts_one_element_array_like_scipy_optimizers_pass():
    eos = EoSMassive(1, 0, heat_bath=False)
    for nc in (True, False):
        assert eos.cs2(np.array([0.5]), number_conservation=nc) == eos.cs2(0.5, number_conservation=nc)


def test_cs2_rejects_arrays_of_temperatures():
    import pytest

    eos = EoSMassive(1, 0, heat_bath=False)
    for T in (np.array([0.5, 0.002]), [0.5, 0.002]):
        with pytest.raises(TypeError, match="scalar T"):
            eos.cs2(T)
