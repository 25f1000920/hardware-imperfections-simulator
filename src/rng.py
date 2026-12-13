from dataclasses import dataclass

import numpy as np

STREAM_NAMES = ("bits", "noise", "tx", "rx")
_NOISE_FREE_KEY = 10**9


def snr_key(snr_db):
    if np.isinf(snr_db) and snr_db > 0:
        return _NOISE_FREE_KEY
    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite or +inf")
    key = int(round((float(snr_db) + 1000.0) * 1000.0))
    if key < 0:
        raise ValueError("SNR below supported range")
    return key


@dataclass
class Streams:
    bits: np.random.Generator
    noise: np.random.Generator
    tx: np.random.Generator
    rx: np.random.Generator


def make_streams(seed, snr_db):
    root = np.random.SeedSequence(entropy=int(seed), spawn_key=(snr_key(snr_db),))
    return Streams(*(np.random.Generator(np.random.PCG64(c)) for c in root.spawn(len(STREAM_NAMES))))
