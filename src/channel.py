
import numpy as np


def snr_db_to_noise_var(snr_db):
    """
    Convert SNR in dB to complex AWGN noise variance.

    Assumes unit average signal power: E[|x|^2] = 1.
    """
    if not np.isfinite(snr_db):
        raise ValueError("SNR must be a finite number.")

    snr_linear = 10 ** (snr_db / 10)
    noise_var = 1.0 / snr_linear

    return noise_var


def add_awgn(x, snr_db, rng):
    """
    Add complex AWGN to a signal.

    Parameters
    ----------
    x : numpy.ndarray
        Input complex-baseband signal.
    snr_db : float
        Desired signal-to-noise ratio in dB.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Signal with complex AWGN added.
    """
    x = np.asarray(x, dtype=np.complex128)

    if x.size == 0:
        raise ValueError("Input signal cannot be empty.")

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    noise_var = snr_db_to_noise_var(snr_db)

    # Split total complex noise variance equally between I and Q.
    noise_std = np.sqrt(noise_var / 2)

    noise = (
        rng.normal(0, noise_std, size=x.shape)
        + 1j * rng.normal(0, noise_std, size=x.shape)
    )

    return x + noise
