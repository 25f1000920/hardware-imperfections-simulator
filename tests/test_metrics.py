import numpy as np
import pytest

from src.metrics import (MetricAccumulator, calculate_achievable_rate, calculate_alpha,
                         calculate_ber, calculate_evm, calculate_sndr)
from src.modulation import generate_bits, modulate
from src.theory import rate_ceiling, sndr_ceiling, sndr_generic, transition_snr_db


def _cn(rng, n, var):
    return np.sqrt(var / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def _symbols(n, modulation="16QAM", seed=0):
    rng = np.random.default_rng(seed)
    k = {"QPSK": 2, "16QAM": 4, "64QAM": 6}[modulation]
    return modulate(generate_bits(n * k, rng), modulation)


def test_ber():
    assert calculate_ber(np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0])) == 0.25
    assert calculate_ber(np.zeros(10), np.zeros(10)) == 0.0
    with pytest.raises(ValueError):
        calculate_ber(np.zeros(3), np.zeros(4))


def test_evm_zero_and_scaled():
    x = _symbols(1000)
    assert calculate_evm(x, x) == 0.0
    assert calculate_evm(0.5 * x, x) == pytest.approx(0.5)
    assert calculate_evm(0.5 * x, x, compensate_gain=True) == pytest.approx(0.0, abs=1e-12)


def test_evm_equals_kappa_without_noise():
    x = _symbols(400_000)
    kappa = 0.08
    y = x + _cn(np.random.default_rng(1), x.size, kappa**2)
    assert calculate_evm(y, x) == pytest.approx(kappa, rel=0.01)


def test_alpha_and_sndr_linear_fit():
    rng = np.random.default_rng(2)
    x = _cn(rng, 200_000, 1.0)
    alpha = 0.8 * np.exp(0.3j)
    y = alpha * x + _cn(rng, x.size, 0.01)
    assert calculate_alpha(y, x) == pytest.approx(alpha, abs=0.005)
    assert calculate_sndr(y, x) == pytest.approx(0.64 / 0.01, rel=0.02)


def test_sndr_ignores_gain():
    x = _symbols(100_000)
    y = x + _cn(np.random.default_rng(3), x.size, 0.01)
    assert calculate_sndr(0.3 * y, x) == pytest.approx(calculate_sndr(y, x), rel=1e-12)


def test_rate():
    assert calculate_achievable_rate(1.0) == pytest.approx(1.0)
    assert calculate_achievable_rate(3.0, block_length=4) == pytest.approx(1.5)
    np.testing.assert_allclose(calculate_achievable_rate(np.array([0.0, 1.0, 3.0])), [0, 1, 2])


def test_accumulator_matches_one_shot():
    rng = np.random.default_rng(4)
    x = _cn(rng, 10_000, 1.0)
    y = 0.9 * x + _cn(rng, x.size, 0.1)
    acc = MetricAccumulator()
    for k in range(0, x.size, 777):
        acc.update(y[k:k + 777], x[k:k + 777])
    alpha, sndr, evm = acc.total()
    assert alpha == pytest.approx(calculate_alpha(y, x), rel=1e-10)
    assert sndr == pytest.approx(calculate_sndr(y, x), rel=1e-10)
    assert evm == pytest.approx(calculate_evm(y, x), rel=1e-10)


def test_accumulator_groups():
    rng = np.random.default_rng(5)
    x = _cn(rng, 3000, 1.0)
    y = x + np.repeat([0.1, 0.3, 0.5], 1000) * _cn(rng, 3000, 1.0)
    acc = MetricAccumulator(3)
    acc.update(y, x, np.repeat([0, 1, 2], 1000))
    _, sndr, _ = acc.per_group()
    for g in range(3):
        sl = slice(1000 * g, 1000 * (g + 1))
        assert sndr[g] == pytest.approx(calculate_sndr(y[sl], x[sl]), rel=1e-10)


def test_generic_theory():
    assert sndr_generic(0.0, 0.0) == pytest.approx(1.0)
    assert sndr_ceiling(0.1) == pytest.approx(100.0)
    assert rate_ceiling(0.175) == pytest.approx(np.log2(1 + 1 / 0.175**2))
    assert transition_snr_db(0.1) == pytest.approx(20.0)
    assert sndr_generic(transition_snr_db(0.1), 0.1) == pytest.approx(50.0)
    assert sndr_generic(200.0, 0.05) == pytest.approx(sndr_ceiling(0.05), rel=1e-6)
