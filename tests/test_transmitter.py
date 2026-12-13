import numpy as np
import pytest

from src.modulation import generate_bits, modulate
from src.tx_impairment import apply_tx_impairment


def test_none_impairment_returns_unchanged_complex_symbols():
    symbols = np.array([1 + 1j, -0.5 + 0.25j, 2 - 3j], dtype=np.complex128)

    output = apply_tx_impairment(
        symbols, {"type": "none"}, np.random.default_rng(42)
    )

    assert output.shape == symbols.shape
    assert output.dtype == np.complex128
    np.testing.assert_array_equal(output, symbols)


def test_generic_impairment_preserves_shape_and_complex_dtype():
    symbols = np.zeros((2, 3), dtype=np.complex128)

    output = apply_tx_impairment(
        symbols, {"type": "generic", "kappa": 0.2}, np.random.default_rng(42)
    )

    assert output.shape == symbols.shape
    assert np.iscomplexobj(output)
    assert output.dtype == np.complex128


def test_generic_impairment_is_reproducible_with_same_seed():
    symbols = np.ones(100, dtype=np.complex128)
    cfg = {"type": "generic", "kappa": 0.1}

    first = apply_tx_impairment(symbols, cfg, np.random.default_rng(17))
    second = apply_tx_impairment(symbols, cfg, np.random.default_rng(17))

    np.testing.assert_array_equal(first, second)


def test_zero_kappa_adds_no_distortion():
    symbols = np.array([1 + 2j, -3 + 0.5j], dtype=np.complex128)

    output = apply_tx_impairment(
        symbols, {"type": "generic", "kappa": 0}, np.random.default_rng(5)
    )

    np.testing.assert_array_equal(output, symbols)


def test_generic_distortion_variance_is_kappa_squared():
    symbols = np.zeros(300_000, dtype=np.complex128)
    kappa = 0.2

    output = apply_tx_impairment(
        symbols, {"type": "generic", "kappa": kappa}, np.random.default_rng(42)
    )

    measured_variance = np.mean(np.abs(output) ** 2)
    assert np.isclose(measured_variance, kappa**2, rtol=0.01)


@pytest.mark.parametrize(
    "modulation, bits_per_symbol", [("QPSK", 2), ("16-QAM", 4)]
)
def test_generic_impairment_evm_equals_kappa(modulation, bits_per_symbol):
    num_symbols = 100_000
    kappa = 0.1
    rng = np.random.default_rng(2025)

    bits = generate_bits(num_symbols * bits_per_symbol, rng)
    x = modulate(bits, modulation)
    y = apply_tx_impairment(x, {"type": "generic", "kappa": kappa}, rng)

    evm = np.sqrt(np.mean(np.abs(y - x) ** 2) / np.mean(np.abs(x) ** 2))
    assert np.isclose(evm, kappa, rtol=0.03)


def test_non_dictionary_configuration_is_rejected():
    with pytest.raises(TypeError, match="dictionary"):
        apply_tx_impairment(np.ones(4), None, np.random.default_rng(1))


def test_unsupported_impairment_type_is_rejected():
    with pytest.raises(ValueError, match="Unsupported transmitter impairment"):
        apply_tx_impairment(
            np.ones(4), {"type": "rapp"}, np.random.default_rng(1)
        )


def test_generic_impairment_requires_kappa():
    with pytest.raises(ValueError, match="requires 'kappa'"):
        apply_tx_impairment(
            np.ones(4), {"type": "generic"}, np.random.default_rng(1)
        )


@pytest.mark.parametrize("kappa", [-0.1, np.nan, np.inf, 1 + 0j, True])
def test_invalid_kappa_is_rejected(kappa):
    with pytest.raises(ValueError, match="finite, non-negative real"):
        apply_tx_impairment(
            np.ones(4), {"type": "generic", "kappa": kappa},
            np.random.default_rng(1),
        )


def test_generic_impairment_requires_numpy_generator():
    with pytest.raises(TypeError, match="Generator"):
        apply_tx_impairment(np.ones(4), {"type": "generic", "kappa": 0.1}, np.random)
