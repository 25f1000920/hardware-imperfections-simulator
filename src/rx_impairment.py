
import numpy as np


def apply_rx_impairment(y, impairment_cfg, rng):
    """
    Apply a receiver impairment to a complex-baseband signal.

    Supported impairment types:
        - "none": No receiver impairment.
        - "generic": Add complex Gaussian impairment with variance kappa^2.

    Parameters
    ----------
    y : numpy.ndarray
        Received complex-baseband signal.
    impairment_cfg : dict
        Configuration dictionary. Examples:
        {"type": "none"}
        {"type": "generic", "kappa": 0.1}
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Signal after receiver impairment.
    """
    y = np.asarray(y, dtype=np.complex128)

    if not isinstance(impairment_cfg, dict):
        raise TypeError("impairment_cfg must be a dictionary.")

    impairment_type = impairment_cfg.get("type")

    if impairment_type == "none":
        return y

    if impairment_type == "generic":
        if "kappa" not in impairment_cfg:
            raise ValueError("Generic impairment requires 'kappa'.")

        kappa = impairment_cfg["kappa"]

        if not np.isscalar(kappa) or not np.isfinite(kappa) or kappa < 0:
            raise ValueError("kappa must be a finite, non-negative number.")

        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator.")

        # Total complex impairment variance is kappa^2.
        impairment_std = kappa / np.sqrt(2)

        eta = (
            rng.normal(0, impairment_std, size=y.shape)
            + 1j * rng.normal(0, impairment_std, size=y.shape)
        )

        return y + eta

    raise ValueError(
        f"Unsupported receiver impairment type: {impairment_type!r}"
    )

import numpy as np


def apply_rx_impairment(y, impairment_cfg, rng):
    """
    Apply a receiver impairment to a complex-baseband signal.

    Supported impairment types:
        - "none": No receiver impairment.
        - "generic": Add complex Gaussian impairment with variance kappa^2.

    Parameters
    ----------
    y : numpy.ndarray
        Received complex-baseband signal.
    impairment_cfg : dict
        Configuration dictionary. Examples:
        {"type": "none"}
        {"type": "generic", "kappa": 0.1}
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    numpy.ndarray
        Signal after receiver impairment.
    """
    y = np.asarray(y, dtype=np.complex128)

    if not isinstance(impairment_cfg, dict):
        raise TypeError("impairment_cfg must be a dictionary.")

    impairment_type = impairment_cfg.get("type")

    if impairment_type == "none":
        return y

    if impairment_type == "generic":
        if "kappa" not in impairment_cfg:
            raise ValueError("Generic impairment requires 'kappa'.")

        kappa = impairment_cfg["kappa"]

        if not np.isscalar(kappa) or not np.isfinite(kappa) or kappa < 0:
            raise ValueError("kappa must be a finite, non-negative number.")

        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator.")

        # Total complex impairment variance is kappa^2.
        impairment_std = kappa / np.sqrt(2)

        eta = (
            rng.normal(0, impairment_std, size=y.shape)
            + 1j * rng.normal(0, impairment_std, size=y.shape)
        )

        return y + eta

    raise ValueError(
        f"Unsupported receiver impairment type: {impairment_type!r}"
    )
