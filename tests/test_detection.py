
import numpy as np
import pytest

from src.detection import detect_symbols, demodulate


def test_qpsk_symbol_detection():
    constellation = np.array([
        1 + 1j,
        -1 + 1j,
        -1 - 1j,
        1 - 1j
    ]) / np.sqrt(2)

    received = constellation.copy()

    detected = detect_symbols(received, constellation)

    np.testing.assert_array_equal(
        detected, np.array([0, 1, 2, 3])
    )


def test_detection_with_small_noise():
    constellation = np.array([
        1 + 1j,
        -1 + 1j,
        -1 - 1j,
        1 - 1j
    ]) / np.sqrt(2)

    received = constellation + np.array([
        0.01 + 0.01j,
        -0.01 + 0.01j,
        -0.01 - 0.01j,
        0.01 - 0.01j
    ])

    detected = detect_symbols(received, constellation)

    np.testing.assert_array_equal(
        detected, np.array([0, 1, 2, 3])
    )


def test_demodulate_indices():
    indices = np.array([0, 1, 2, 3])

    bits = demodulate(indices, bits_per_symbol=2)

    expected = np.array([
        0, 0,
        0, 1,
        1, 0,
        1, 1
    ], dtype=np.uint8)

    np.testing.assert_array_equal(bits, expected)


def test_empty_received_signal():
    constellation = np.array([1 + 1j, -1 - 1j])

    with pytest.raises(ValueError):
        detect_symbols(np.array([]), constellation)


def test_empty_constellation():
    with pytest.raises(ValueError):
        detect_symbols(np.array([1 + 1j]), np.array([]))


def test_invalid_symbol_index():
    with pytest.raises(ValueError):
        demodulate(np.array([4]), bits_per_symbol=2)
