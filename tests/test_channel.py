
import numpy as np
import pytest

from src.channel import snr_db_to_noise_var, add_awgn


def test_snr_db_to_noise_var():
    assert np.isclose(snr_db_to_noise_var(0), 1.0)
    assert np.isclose(snr_db_to_noise_var(10), 0.1)
    assert np.isclose(snr_db_to_noise_var(20), 0.01)


def test_add_awgn_noise_power():
    rng = np.random.default_rng(42)

    x = np.ones(200_000, dtype=np.complex128)
    snr_db = 10

    y = add_awgn(x, snr_db, rng)
    noise = y - x

    measured_noise_power = np.mean(np.abs(noise) ** 2)
    expected_noise_power = 0.1

    assert np.isclose(
        measured_noise_power,
        expected_noise_power,
        rtol=0.02
    )


def test_add_awgn_reproducibility():
    x = np.ones(100, dtype=np.complex128)

    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)

    y1 = add_awgn(x, 10, rng1)
    y2 = add_awgn(x, 10, rng2)

    assert np.array_equal(y1, y2)


def test_empty_signal_rejected():
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError):
        add_awgn(np.array([]), 10, rng)


def test_invalid_rng_rejected():
    x = np.ones(100, dtype=np.complex128)

    with pytest.raises(TypeError):
        add_awgn(x, 10, np.random)
