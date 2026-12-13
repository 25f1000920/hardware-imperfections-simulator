from dataclasses import dataclass, field, replace

import numpy as np

SUPPORTED_MODULATIONS = ("QPSK", "16QAM", "64QAM")
DEFAULT_PILOT = complex((1 + 1j) / np.sqrt(2))


def _default_snr_db():
    return np.arange(-5.0, 41.0, 1.0)


def _no_impairment():
    return {"type": "none"}


@dataclass
class SimConfig:
    modulations: tuple = SUPPORTED_MODULATIONS
    snr_db: np.ndarray = field(default_factory=_default_snr_db)
    num_symbols: int = 100_000
    batch_size: int = 20_000
    seed: int = 2026
    tx_impairment: dict = field(default_factory=_no_impairment)
    rx_impairment: dict = field(default_factory=_no_impairment)
    block_length: int | None = None
    pilot_symbol: complex = DEFAULT_PILOT
    min_bit_errors: int | None = None
    max_symbols: int | None = None
    keep_samples: bool = False

    def __post_init__(self):
        self.snr_db = np.atleast_1d(np.asarray(self.snr_db, dtype=float))
        if isinstance(self.modulations, str):
            self.modulations = (self.modulations,)
        self.modulations = tuple(m.strip().upper().replace("-", "") for m in self.modulations)
        for m in self.modulations:
            if m not in SUPPORTED_MODULATIONS:
                raise ValueError(f"Unsupported modulation {m!r}")
        if not isinstance(self.num_symbols, (int, np.integer)) or self.num_symbols <= 0:
            raise ValueError("num_symbols must be a positive integer")
        if not isinstance(self.batch_size, (int, np.integer)) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if self.block_length is not None and self.block_length < 2:
            raise ValueError("block_length must be None or at least 2")
        if not np.isclose(abs(self.pilot_symbol), 1.0):
            raise ValueError("pilot_symbol must have unit energy")
        if self.max_symbols is not None and self.max_symbols < self.num_symbols:
            raise ValueError("max_symbols must be at least num_symbols")
        for name in ("tx_impairment", "rx_impairment"):
            cfg = getattr(self, name)
            if not isinstance(cfg, dict) or "type" not in cfg:
                raise ValueError(f"{name} must be a dict with a 'type' key")

    def with_updates(self, **changes):
        return replace(self, **changes)


def generic_tx(kappa):
    return {"type": "generic", "kappa": float(kappa)}


def generic_rx(kappa):
    return {"type": "generic", "kappa": float(kappa)}
