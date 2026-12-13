import numpy as np
import pytest

from src.modulation import generate_bits, get_constellation, modulate


MODULATIONS = [
    ("QPSK", 2, 4),
    ("16-QAM", 4, 16),
    ("64-QAM", 6, 64),
]


def test_generate_bits_reproducibility_and_shape():
    first = generate_bits(101, np.random.default_rng(42))
    second = generate_bits(101, np.random.default_rng(42))

    assert first.shape == (101,)
    assert first.dtype == np.uint8
    assert np.all((first == 0) | (first == 1))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("modulation, bits_per_symbol, size", MODULATIONS)
def test_constellation_size_types_and_binary_label_order(
    modulation, bits_per_symbol, size
):
    points, bit_labels = get_constellation(modulation)

    assert points.shape == (size,)
    assert points.dtype == np.complex128
    assert bit_labels.shape == (size, bits_per_symbol)
    assert bit_labels.dtype == np.uint8

    shifts = np.arange(bits_per_symbol - 1, -1, -1, dtype=np.uint64)
    expected_labels = (
        (np.arange(size, dtype=np.uint8)[:, np.newaxis] >> shifts) & 1
    ).astype(np.uint8)
    np.testing.assert_array_equal(bit_labels, expected_labels)


@pytest.mark.parametrize("modulation, _, _size", MODULATIONS)
def test_constellation_average_power_is_one(modulation, _, _size):
    points, _ = get_constellation(modulation)
    assert np.isclose(np.mean(np.abs(points) ** 2), 1.0)


@pytest.mark.parametrize("modulation, bits_per_symbol, size", MODULATIONS)
def test_gray_coding_on_both_axes(modulation, bits_per_symbol, size):
    points, bit_labels = get_constellation(modulation)
    axis_bits = bits_per_symbol // 2

    for axis in (0, 1):
        coordinates = points.real if axis == 0 else points.imag
        other_coordinates = points.imag if axis == 0 else points.real
        axis_slice = slice(0, axis_bits) if axis == 0 else slice(axis_bits, None)
        levels = np.unique(coordinates)
        lowest_other_level = np.min(other_coordinates)

        labels_in_level_order = []
        for level in levels:
            candidates = np.flatnonzero(
                np.isclose(coordinates, level)
                & np.isclose(other_coordinates, lowest_other_level)
            )
            assert candidates.size == 1
            labels_in_level_order.append(bit_labels[candidates[0], axis_slice])

        for left, right in zip(labels_in_level_order, labels_in_level_order[1:]):
            assert np.count_nonzero(left != right) == 1


@pytest.mark.parametrize("modulation, bits_per_symbol, _size", MODULATIONS)
def test_every_horizontal_and_vertical_neighbor_is_gray_coded(
    modulation, bits_per_symbol, _size
):
    points, bit_labels = get_constellation(modulation)
    axis_bits = bits_per_symbol // 2
    i_levels = np.unique(points.real)
    q_levels = np.unique(points.imag)

    def point_index(i_level, q_level):
        matches = np.flatnonzero(
            np.isclose(points.real, i_level) & np.isclose(points.imag, q_level)
        )
        assert matches.size == 1
        return matches[0]

    # Check every horizontal edge: only the I-axis label group changes, by
    # exactly one bit; the Q-axis label group stays the same.
    for q_level in q_levels:
        for left_i, right_i in zip(i_levels, i_levels[1:]):
            left = bit_labels[point_index(left_i, q_level)]
            right = bit_labels[point_index(right_i, q_level)]
            assert np.count_nonzero(left[:axis_bits] != right[:axis_bits]) == 1
            assert np.count_nonzero(left[axis_bits:] != right[axis_bits:]) == 0

    # Check every vertical edge: only the Q-axis label group changes, by
    # exactly one bit; the I-axis label group stays the same.
    for i_level in i_levels:
        for lower_q, upper_q in zip(q_levels, q_levels[1:]):
            lower = bit_labels[point_index(i_level, lower_q)]
            upper = bit_labels[point_index(i_level, upper_q)]
            assert np.count_nonzero(lower[:axis_bits] != upper[:axis_bits]) == 0
            assert np.count_nonzero(lower[axis_bits:] != upper[axis_bits:]) == 1


@pytest.mark.parametrize("modulation, bits_per_symbol, size", MODULATIONS)
def test_modulate_uses_binary_index_and_round_trips_labels(
    modulation, bits_per_symbol, size
):
    points, bit_labels = get_constellation(modulation)

    modulated = modulate(bit_labels.reshape(-1), modulation)
    assert modulated.shape == (size,)
    assert modulated.dtype == np.complex128
    np.testing.assert_array_equal(modulated, points)

    # The receiver converts index i to the MSB-first binary representation of
    # i, so verify that each label's binary value is its point index.
    shifts = 1 << np.arange(bits_per_symbol - 1, -1, -1)
    indices_from_labels = bit_labels @ shifts
    np.testing.assert_array_equal(indices_from_labels, np.arange(size))


@pytest.mark.parametrize("modulation, bits_per_symbol, _size", MODULATIONS)
def test_modulate_rejects_non_divisible_bit_length(
    modulation, bits_per_symbol, _size
):
    with pytest.raises(ValueError, match="divisible"):
        modulate(np.zeros(bits_per_symbol + 1, dtype=np.uint8), modulation)


@pytest.mark.parametrize("modulation", ["", "8QAM", "BPSK", None])
def test_invalid_modulation_raises_value_error(modulation):
    with pytest.raises(ValueError, match="Unsupported modulation|modulation must"):
        get_constellation(modulation)


def test_modulate_rejects_non_binary_values():
    with pytest.raises(ValueError, match="only 0 and 1"):
        modulate(np.array([0, 2], dtype=np.uint8), "QPSK")


def test_generate_bits_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="non-negative integer"):
        generate_bits(-1, np.random.default_rng(1))
    with pytest.raises(TypeError, match="Generator"):
        generate_bits(8, np.random)
