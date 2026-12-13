import time
from dataclasses import dataclass

import numpy as np

from src.blocks import batch_length, make_layout, round_to_blocks
from src.channel import add_awgn, snr_db_to_noise_var
from src.config import SimConfig
from src.detection import demodulate, detect_symbols
from src.metrics import MetricAccumulator, calculate_achievable_rate
from src.modulation import generate_bits, get_constellation, modulate
from src.rng import make_streams
from src.rx_impairment import apply_rx_impairment
from src.tx_impairment import apply_tx_impairment


@dataclass
class SlotContext:
    index: np.ndarray
    snr_db: float
    noise_var: float
    layout: object
    x: np.ndarray
    state: dict

    @property
    def start_index(self):
        return int(self.index[0])

    @property
    def block_index(self):
        return None if self.layout is None else self.layout.block_index(self.index)

    @property
    def position(self):
        return None if self.layout is None else self.layout.position(self.index)

    @property
    def is_pilot(self):
        if self.layout is None:
            return np.zeros(self.index.size, dtype=bool)
        return self.layout.is_pilot(self.index)


def _canonical(modulation):
    return modulation.strip().upper().replace("-", "")


def run_simulation(cfg, modulation, snr_db):
    modulation = _canonical(modulation)
    snr_db = float(snr_db)
    noise_free = np.isinf(snr_db)
    noise_var = 0.0 if noise_free else snr_db_to_noise_var(snr_db)
    layout = make_layout(cfg)
    points, labels = get_constellation(modulation)
    bits_per_symbol = labels.shape[1]
    streams = make_streams(cfg.seed, snr_db)
    tx_state, rx_state = {}, {}

    target = round_to_blocks(cfg.num_symbols, layout)
    cap = round_to_blocks(cfg.max_symbols, layout) if cfg.max_symbols else target
    step = batch_length(cfg.batch_size, layout)

    acc = MetricAccumulator()
    acc_pos = MetricAccumulator(layout.block_length) if layout else None
    num_bits = 0
    num_errors = 0
    done = 0
    kept = {"index": [], "x": [], "y": [], "bits": [], "bits_hat": []}

    while done < cap:
        if done >= target and (cfg.min_bit_errors is None or num_errors >= cfg.min_bit_errors):
            break
        nb = min(step, cap - done)
        index = np.arange(done, done + nb, dtype=np.int64)
        data = layout.is_data(index) if layout else np.ones(nb, dtype=bool)
        num_data = int(np.count_nonzero(data))

        bits = generate_bits(num_data * bits_per_symbol, streams.bits)
        x = np.empty(nb, dtype=np.complex128)
        x[data] = modulate(bits, modulation)
        if layout:
            x[~data] = layout.pilot_symbol

        tx_ctx = SlotContext(index, snr_db, noise_var, layout, x, tx_state)
        s = apply_tx_impairment(x, cfg.tx_impairment, streams.tx, ctx=tx_ctx)
        r = s if noise_free else add_awgn(s, snr_db, streams.noise)
        rx_ctx = SlotContext(index, snr_db, noise_var, layout, x, rx_state)
        y = apply_rx_impairment(r, cfg.rx_impairment, streams.rx, ctx=rx_ctx)
        if y.shape != x.shape:
            raise ValueError("impairments must return one sample per symbol")

        bits_hat = demodulate(detect_symbols(y[data], points), bits_per_symbol)
        num_errors += int(np.count_nonzero(bits_hat != bits))
        num_bits += bits.size
        acc.update(y[data], x[data])
        if acc_pos is not None:
            acc_pos.update(y[data], x[data], layout.position(index[data]))

        if cfg.keep_samples:
            for key, val in zip(kept, (index, x, y, bits, bits_hat)):
                kept[key].append(val)
        done += nb

    alpha, sndr, evm = acc.total()
    result = {
        "modulation": modulation,
        "snr_db": snr_db,
        "ber": num_errors / max(num_bits, 1),
        "evm": evm,
        "sndr": sndr,
        "rate": calculate_achievable_rate(sndr, cfg.block_length),
        "alpha": alpha,
        "num_symbols": done,
        "num_bits": num_bits,
        "num_bit_errors": num_errors,
    }
    if acc_pos is not None:
        a_pos, s_pos, e_pos = acc_pos.per_group()
        a_pos[0], s_pos[0], e_pos[0] = np.nan, np.nan, np.nan
        result.update(alpha_per_position=a_pos, sndr_per_position=s_pos, evm_per_position=e_pos)
    if cfg.keep_samples:
        result["samples"] = {k: np.concatenate(v) for k, v in kept.items()}
    return result


_ARRAY_KEYS = ("ber", "evm", "sndr", "rate", "alpha", "num_symbols", "num_bits", "num_bit_errors")


def run_snr_sweep(cfg, modulation, verbose=False):
    points = []
    for snr_db in cfg.snr_db:
        p = run_simulation(cfg, modulation, snr_db)
        points.append(p)
        if verbose:
            print(
                f"{p['modulation']:>6}  SNR {p['snr_db']:6.1f} dB  BER {p['ber']:.3e}  "
                f"EVM {p['evm']:.4f}  SNDR {10 * np.log10(p['sndr']):6.2f} dB  rate {p['rate']:.3f}"
            )
    sweep = {"modulation": _canonical(modulation), "snr_db": np.asarray(cfg.snr_db, dtype=float)}
    for key in _ARRAY_KEYS:
        sweep[key] = np.array([p[key] for p in points])
    sweep["sndr_db"] = 10 * np.log10(sweep["sndr"])
    if cfg.block_length is not None:
        for key in ("alpha_per_position", "sndr_per_position", "evm_per_position"):
            sweep[key] = np.vstack([p[key] for p in points])
    if cfg.keep_samples:
        sweep["samples"] = {p["snr_db"]: p["samples"] for p in points}
    return sweep


def run_all(cfg, verbose=False):
    return {m: run_snr_sweep(cfg, m, verbose) for m in cfg.modulations}


if __name__ == "__main__":
    start = time.time()
    config = SimConfig(snr_db=np.arange(-5.0, 41.0, 5.0))
    run_all(config, verbose=True)
    print(f"done in {time.time() - start:.1f} s")
