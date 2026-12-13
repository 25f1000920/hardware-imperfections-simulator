import numpy as np
import pytest

import src.simulation as simulation
from src.blocks import BlockLayout, batch_length, round_to_blocks
from src.config import SimConfig, generic_tx
from src.rng import make_streams
from src.simulation import run_simulation, run_snr_sweep
from src.theory import ber_awgn, linear_to_db, rate_ceiling, sndr_generic


def _cfg(**kw):
    base = dict(modulations=("16QAM",), snr_db=[0.0, 10.0], num_symbols=6000, batch_size=2000, seed=7)
    base.update(kw)
    return SimConfig(**base)


def test_config_validation():
    assert SimConfig(modulations="16-QAM").modulations == ("16QAM",)
    with pytest.raises(ValueError):
        SimConfig(modulations=("8PSK",))
    with pytest.raises(ValueError):
        SimConfig(block_length=1)
    with pytest.raises(ValueError):
        SimConfig(tx_impairment={"kappa": 0.1})
    cfg = SimConfig()
    assert cfg.snr_db[0] == -5.0 and cfg.snr_db[-1] == 40.0 and cfg.num_symbols >= 100_000
    assert cfg.with_updates(seed=1).seed == 1 and cfg.seed == 2026


def test_streams_are_independent_and_keyed_by_snr():
    a, b = make_streams(1, 10.0), make_streams(1, 10.0)
    assert a.noise.random() == b.noise.random()
    assert make_streams(1, 10.0).bits.random() != make_streams(1, 10.0).noise.random()
    assert make_streams(1, 10.0).bits.random() != make_streams(1, 11.0).bits.random()


def test_same_seed_same_result_and_new_seed_differs():
    a = run_snr_sweep(_cfg(keep_samples=True, tx_impairment=generic_tx(0.1)), "16QAM")
    b = run_snr_sweep(_cfg(keep_samples=True, tx_impairment=generic_tx(0.1)), "16QAM")
    c = run_snr_sweep(_cfg(keep_samples=True, seed=8, tx_impairment=generic_tx(0.1)), "16QAM")
    assert np.array_equal(a["samples"][10.0]["y"], b["samples"][10.0]["y"])
    assert not np.array_equal(a["samples"][10.0]["y"], c["samples"][10.0]["y"])


def test_snr_point_does_not_depend_on_grid():
    a = run_snr_sweep(_cfg(snr_db=[10.0], keep_samples=True), "QPSK")
    b = run_snr_sweep(_cfg(snr_db=[0.0, 5.0, 10.0], keep_samples=True), "QPSK")
    assert np.array_equal(a["samples"][10.0]["y"], b["samples"][10.0]["y"])


def test_impairment_does_not_change_bits_or_noise():
    a = run_simulation(_cfg(keep_samples=True), "16QAM", 10.0)
    b = run_simulation(_cfg(keep_samples=True, tx_impairment=generic_tx(0.1)), "16QAM", 10.0)
    assert np.array_equal(a["samples"]["bits"], b["samples"]["bits"])
    c = run_simulation(_cfg(keep_samples=True, rx_impairment={"type": "generic", "kappa": 0.1}), "16QAM", 10.0)
    eta = c["samples"]["y"] - a["samples"]["y"]
    assert np.mean(np.abs(eta) ** 2) == pytest.approx(0.01, rel=0.05)
    assert abs(np.mean(eta * np.conj(a["samples"]["x"]))) < 0.005
    assert np.array_equal(a["samples"]["x"], c["samples"]["x"])


def _probe(monkeypatch, slot, calls):
    original = getattr(simulation, slot)

    def wrapped(sig, cfg, rng, ctx=None):
        calls.append(ctx)
        return original(sig, cfg, rng, ctx=ctx)
    monkeypatch.setattr(simulation, slot, wrapped)


def test_chronological_indices(monkeypatch):
    calls = []
    _probe(monkeypatch, "apply_rx_impairment", calls)
    res = run_simulation(_cfg(batch_size=999, keep_samples=True), "QPSK", 5.0)
    idx = np.concatenate([c.index for c in calls])
    assert np.array_equal(idx, np.arange(6000))
    assert np.array_equal(res["samples"]["index"], np.arange(6000))


def test_state_persists_across_batches(monkeypatch):
    def walk(sig, cfg, rng, ctx=None):
        theta = ctx.state.get("theta", 0.0) + np.cumsum(np.full(sig.size, 0.001))
        ctx.state["theta"] = theta[-1]
        ctx.state.setdefault("trace", []).append(theta)
        return sig
    monkeypatch.setattr(simulation, "apply_rx_impairment", walk)
    states = []
    original = simulation.SlotContext

    def capture(*args):
        c = original(*args)
        states.append(c.state)
        return c
    monkeypatch.setattr(simulation, "SlotContext", capture)
    run_simulation(_cfg(batch_size=37), "QPSK", 5.0)
    trace = np.concatenate(states[-1]["trace"])
    np.testing.assert_allclose(trace, 0.001 * np.arange(1, 6001), atol=1e-9)


def test_block_layout():
    layout = BlockLayout(5, complex((1 + 1j) / np.sqrt(2)))
    n = np.arange(12)
    assert np.array_equal(layout.position(n), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1])
    assert np.array_equal(layout.pilot_indices(n), [0, 5, 10])
    assert np.array_equal(layout.pilot_of(n), [0, 0, 0, 0, 0, 5, 5, 5, 5, 5, 10, 10])
    assert layout.data_fraction == pytest.approx(0.8)
    assert round_to_blocks(1001, layout) == 1005
    assert batch_length(64, layout) == 60 and batch_length(3, layout) == 5


def test_pilots_and_block_aligned_batches(monkeypatch):
    calls = []
    _probe(monkeypatch, "apply_rx_impairment", calls)
    cfg = _cfg(num_symbols=1001, batch_size=64, block_length=10, keep_samples=True)
    res = run_simulation(cfg, "16QAM", 20.0)
    assert res["num_symbols"] == 1010
    assert all(c.start_index % 10 == 0 for c in calls)
    assert np.allclose(res["samples"]["x"][::10], cfg.pilot_symbol)
    assert res["num_bits"] == 101 * 9 * 4
    assert np.isnan(res["sndr_per_position"][0]) and res["sndr_per_position"].shape == (10,)
    assert res["rate"] == pytest.approx(0.9 * np.log2(1 + res["sndr"]))


def test_noise_free_point():
    res = run_simulation(_cfg(num_symbols=200_000, batch_size=50_000, tx_impairment=generic_tx(0.1)),
                         "16QAM", np.inf)
    assert res["evm"] == pytest.approx(0.1, rel=0.01)
    assert res["sndr"] == pytest.approx(100.0, rel=0.02)
    ideal = run_simulation(_cfg(), "64QAM", np.inf)
    assert ideal["num_bit_errors"] == 0 and ideal["evm"] == 0.0


@pytest.mark.parametrize("modulation", ["QPSK", "16QAM"])
def test_ideal_ber_matches_theory(modulation):
    snr = np.array([0.0, 6.0])
    res = run_snr_sweep(_cfg(snr_db=snr, num_symbols=100_000, batch_size=50_000), modulation)
    assert np.all(np.abs(res["ber"] / ber_awgn(modulation, snr) - 1) < 0.1)


def test_generic_sndr_and_rate_ceiling():
    snr = np.array([-5.0, 10.0, 25.0, 40.0])
    for kappa in (0.05, 0.175):
        res = run_snr_sweep(_cfg(snr_db=snr, num_symbols=100_000, batch_size=50_000,
                                 tx_impairment=generic_tx(kappa)), "16QAM")
        assert np.all(np.abs(res["sndr_db"] - linear_to_db(sndr_generic(snr, kappa))) < 0.15)
    assert res["rate"][-1] == pytest.approx(rate_ceiling(0.175), abs=0.02)


def test_min_bit_errors_extends_run():
    cfg = _cfg(snr_db=[8.0], num_symbols=1000, batch_size=1000, min_bit_errors=100, max_symbols=200_000)
    res = run_simulation(cfg, "QPSK", 8.0)
    assert res["num_symbols"] > 1000
    assert res["num_bit_errors"] >= 100 or res["num_symbols"] == 200_000
