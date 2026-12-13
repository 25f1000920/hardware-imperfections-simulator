"""Transmitter impairment models for the common simulation pipeline."""

import numbers

import numpy as np


def apply_tx_impairment(x, impairment_cfg, rng, ctx=None):
    """Apply no impairment or generic additive complex Gaussian distortion.

    The generic model adds ``eta ~ CN(0, kappa**2)``. Its real and imaginary
    components each have variance ``kappa**2 / 2``. ``ctx`` carries the symbol
    indices, block positions and persistent state of the current batch.
    """
    x = np.asarray(x, dtype=np.complex128)

    if not isinstance(impairment_cfg, dict):
        raise TypeError("impairment_cfg must be a dictionary.")

    impairment_type = impairment_cfg.get("type")
    if impairment_type == "none":
        return x

    if impairment_type != "generic":
        raise ValueError(
            f"Unsupported transmitter impairment type: {impairment_type!r}"
        )

    if "kappa" not in impairment_cfg:
        raise ValueError("Generic impairment requires 'kappa'.")

    kappa = impairment_cfg["kappa"]
    if (
        not isinstance(kappa, numbers.Real)
        or isinstance(kappa, (bool, np.bool_))
        or not np.isfinite(kappa)
        or kappa < 0
    ):
        raise ValueError("kappa must be a finite, non-negative real number.")

    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator.")

    component_std = kappa / np.sqrt(2.0)
    eta = (
        rng.normal(0.0, component_std, size=x.shape)
        + 1j * rng.normal(0.0, component_std, size=x.shape)
    )
    return x + eta
