
import numpy as np


def detect_symbols(y, constellation):
    """
    Detect transmitted symbols using minimum Euclidean distance.

    Parameters
    ----------
    y : numpy.ndarray
        Received complex symbols.
    constellation : numpy.ndarray
        Ordered array of complex constellation points.

    Returns
    -------
    numpy.ndarray
        Detected constellation indices.
    """
    y = np.asarray(y, dtype=np.complex128)
    constellation = np.asarray(constellation, dtype=np.complex128)

    if y.ndim != 1 or constellation.ndim != 1:
        raise ValueError("Input and constellation must be 1D arrays.")

    if y.size == 0:
        raise ValueError("Received signal cannot be empty.")

    if constellation.size == 0:
        raise ValueError("Constellation cannot be empty.")

    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(constellation)):
        raise ValueError("Inputs must contain finite values.")

    # Calculate squared Euclidean distance to every constellation point.
    distances = np.abs(y[:, np.newaxis] - constellation[np.newaxis, :]) ** 2

    # Return the index of the closest constellation point.
    return np.argmin(distances, axis=1)


def demodulate(symbol_indices, bits_per_symbol):
    """
    Convert detected constellation indices into binary bits.

    The index ordering must match the transmitter's bit-to-symbol mapping.
    """
    symbol_indices = np.asarray(symbol_indices)

    if symbol_indices.ndim != 1:
        raise ValueError("Symbol indices must be a 1D array.")

    if not isinstance(bits_per_symbol, (int, np.integer)) or isinstance(
        bits_per_symbol, (bool, np.bool_)
    ) or bits_per_symbol <= 0:
        raise ValueError("bits_per_symbol must be a positive integer.")

    if not np.issubdtype(symbol_indices.dtype, np.integer):
        raise TypeError("Symbol indices must be integers.")

    if np.any(symbol_indices < 0) or np.any(
        symbol_indices >= 2 ** bits_per_symbol
    ):
        raise ValueError("Symbol index outside valid range.")

    # Convert each index to its fixed-width binary representation.
    shifts = np.arange(bits_per_symbol - 1, -1, -1)
    bits = ((symbol_indices[:, None] >> shifts) & 1).astype(np.uint8)

    return bits.reshape(-1)
