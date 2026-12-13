import numpy as np
from scipy.special import erfc

_ORDER = {"QPSK": 4, "16QAM": 16, "64QAM": 64}


def db_to_linear(db):
    return 10.0 ** (np.asarray(db, dtype=float) / 10.0)


def linear_to_db(lin):
    return 10.0 * np.log10(np.asarray(lin, dtype=float))


def qfunc(z):
    return 0.5 * erfc(np.asarray(z, dtype=float) / np.sqrt(2.0))


def ber_awgn(modulation, snr_db):
    m = _ORDER[modulation.strip().upper().replace("-", "")]
    snr = np.atleast_1d(db_to_linear(snr_db))
    sqrt_m = int(np.sqrt(m))
    bits_per_axis = int(np.log2(sqrt_m))
    scale = np.sqrt(3.0 * snr / (2.0 * (m - 1)))
    total = np.zeros_like(snr)
    for k in range(1, bits_per_axis + 1):
        for i in range(int((1 - 2.0**-k) * sqrt_m)):
            q = i * 2 ** (k - 1) / sqrt_m
            weight = (-1) ** int(np.floor(q)) * (2 ** (k - 1) - np.floor(q + 0.5))
            total += weight * erfc((2 * i + 1) * scale)
    ber = total / (sqrt_m * bits_per_axis)
    return float(ber[0]) if np.ndim(snr_db) == 0 else ber


def sndr_generic(snr_db, kappa):
    snr = db_to_linear(snr_db)
    return snr / (kappa**2 * snr + 1.0)


def sndr_ceiling(kappa):
    return 1.0 / kappa**2


def rate_ceiling(kappa):
    return float(np.log2(1.0 + 1.0 / kappa**2))


def transition_snr_db(kappa):
    return float(linear_to_db(1.0 / kappa**2))
