
import numpy as np
import pytest

from src.rx_impairment import apply_rx_impairment


def test_none_impairment():
    y = np.array([1 + 1j, -1 + 0.5j])
    rng = np.random.default_rng(42)

    output = apply_rx_impairment(y, {"type": "none"}, rng)

    np.testing.assert_array_equal(output, y)


def test_generic_impairment_power():
    y = np.zeros(200_000, dtype=np.complex128)
    kappa = 0.2
    rng = np.random.default_rng(42)

    output = apply_rx_impairment(
        y, {"type": "generic", "kappa": kappa}, rng
    )

    measured_power = np.mean(np.abs(output) ** 2)
    expected_power = kappa**2

    assert np.isclose(measured_power, expected_power, rtol=0.02)


def test_zero_kappa():
    y = np.array([1 + 1j, 2 - 1j])
    rng = np.random.default_rng(42)

    output = apply_rx_impairment(
        y, {"type": "generic", "kappa": 0}, rng
    )

    np.testing.assert_array_equal(output, y)


def test_missing_kappa():
    y = np.ones(10, dtype=np.complex128)
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError):
        apply_rx_impairment(y, {"type": "generic"}, rng)


def test_negative_kappa():
    y = np.ones(10, dtype=np.complex128)
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError):
        apply_rx_impairment(
            y, {"type": "generic", "kappa": -0.1}, rng
        )


def test_unsupported_impairment():
    y = np.ones(10, dtype=np.complex128)
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError):
        apply_rx_impairment(y, {"type": "unknown"}, rng)


def test_invalid_rng():
    y = np.ones(10, dtype=np.complex128)

    with pytest.raises(TypeError):
        apply_rx_impairment(
            y, {"type": "generic", "kappa": 0.1}, np.random
        )
