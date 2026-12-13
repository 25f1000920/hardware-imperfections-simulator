"""Bit generation and Gray-coded QAM modulation helpers."""

import numpy as np


_MODULATIONS = {
    "QPSK": {
        "bits_per_symbol": 2,
        "axis_levels": (-1, 1),
        "axis_gray_labels": ((0,), (1,)),
        "normalization": np.sqrt(2.0),
    },
    "16QAM": {
        "bits_per_symbol": 4,
        "axis_levels": (-3, -1, 1, 3),
        "axis_gray_labels": ((0, 0), (0, 1), (1, 1), (1, 0)),
        "normalization": np.sqrt(10.0),
    },
    "64QAM": {
        "bits_per_symbol": 6,
        "axis_levels": (-7, -5, -3, -1, 1, 3, 5, 7),
        "axis_gray_labels": (
            (0, 0, 0),
            (0, 0, 1),
            (0, 1, 1),
            (0, 1, 0),
            (1, 1, 0),
            (1, 1, 1),
            (1, 0, 1),
            (1, 0, 0),
        ),
        "normalization": np.sqrt(42.0),
    },
}


def _canonical_modulation_name(modulation):
    """Return a supported modulation name in the project's canonical form."""
    if not isinstance(modulation, str):
        raise ValueError("modulation must be QPSK, 16-QAM, or 64-QAM.")

    # Accept the hyphenated names in the project brief and the unhyphenated
    # names used in the architecture document.
    name = modulation.strip().upper().replace("-", "")
    if name not in _MODULATIONS:
        raise ValueError(
            f"Unsupported modulation {modulation!r}; expected QPSK, 16-QAM, or 64-QAM."
        )
    return name


def generate_bits(num_bits, rng):
    """Generate ``num_bits`` reproducible random bits as a uint8 array."""
    if not isinstance(num_bits, (int, np.integer)) or isinstance(
        num_bits, (bool, np.bool_)
    ):
        raise ValueError("num_bits must be a non-negative integer.")
    if num_bits < 0:
        raise ValueError("num_bits must be a non-negative integer.")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    return rng.integers(0, 2, size=num_bits, dtype=np.uint8)


def get_constellation(modulation):
    """Return normalized points and MSB-first Gray labels in binary order.

    The label's first half selects the I level and its second half selects the
    Q level. Thus points[i] corresponds to bit_labels[i], where i is the
    ordinary binary value of that label.
    """
    name = _canonical_modulation_name(modulation)
    spec = _MODULATIONS[name]
    bits_per_symbol = spec["bits_per_symbol"]
    axis_bits = bits_per_symbol // 2
    num_points = 1 << bits_per_symbol

    shifts = np.arange(bits_per_symbol - 1, -1, -1, dtype=np.uint64)
    bit_labels = (
        (np.arange(num_points, dtype=np.uint64)[:, np.newaxis] >> shifts) & 1
    ).astype(np.uint8)

    gray_to_level = {
        label: level
        for label, level in zip(spec["axis_gray_labels"], spec["axis_levels"])
    }
    points = np.empty(num_points, dtype=np.complex128)
    for index, label in enumerate(bit_labels):
        i_label = tuple(int(bit) for bit in label[:axis_bits])
        q_label = tuple(int(bit) for bit in label[axis_bits:])
        i_level = gray_to_level[i_label]
        q_level = gray_to_level[q_label]
        points[index] = (i_level + 1j * q_level) / spec["normalization"]

    return points, bit_labels


def modulate(bits, modulation):
    """Map consecutive MSB-first bit groups to normalized QAM symbols."""
    name = _canonical_modulation_name(modulation)
    bits_array = np.asarray(bits)
    if bits_array.ndim != 1:
        raise ValueError("bits must be a one-dimensional array.")
    if not np.all((bits_array == 0) | (bits_array == 1)):
        raise ValueError("bits must contain only 0 and 1.")

    bits_per_symbol = _MODULATIONS[name]["bits_per_symbol"]
    if bits_array.size % bits_per_symbol != 0:
        raise ValueError(
            f"Number of bits ({bits_array.size}) must be divisible by "
            f"{bits_per_symbol} for {name}."
        )

    bit_groups = bits_array.astype(np.uint64, copy=False).reshape(
        -1, bits_per_symbol
    )
    shifts = np.arange(bits_per_symbol - 1, -1, -1, dtype=np.uint64)
    indices = np.sum(bit_groups << shifts, axis=1)
    points, _ = get_constellation(name)
    return points[indices]
