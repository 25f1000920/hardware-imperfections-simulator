# Architecture and Module Interfaces

Convention: all signal arrays are 1-D `numpy` arrays. Symbols are `complex128`, bits are `uint8` (0/1), SNR is in dB unless stated. Every random function takes a `numpy.random.Generator` (`rng`) so results are reproducible.

## Pipeline

```
generate_bits -> modulate -> (pilots) -> apply_tx_impairment -> add_awgn -> apply_rx_impairment
   -> detect_symbols -> demodulate -> BER
                     \-> EVM / SNDR / achievable rate (data symbols only)
```

Models: AWGN `y = x + n`, `n ~ CN(0, sigma^2)`, `SNR = 1/sigma^2`. Generic hardware: `y = x + eta + n`, `eta ~ CN(0, kappa^2)`.
Metrics: `alpha = E[y x*] / E[|x|^2]`, `d = y - alpha x`, `SNDR = |alpha|^2 E[|x|^2] / E[|d|^2]`, `rate = log2(1 + SNDR)`, times `(1 - 1/N)` with pilots.

## Modules

### `config.py` (Member 3)
`SimConfig` dataclass:

| Field | Default | Meaning |
|---|---|---|
| `modulations` | `("QPSK", "16QAM", "64QAM")` | used by `run_all` |
| `snr_db` | -5 to 40 dB, step 1 | SNR grid; `np.inf` allowed (noise-free) |
| `num_symbols` | 100000 | symbols per SNR point, pilots included, rounded up to whole blocks |
| `batch_size` | 20000 | symbols processed at once (memory only) |
| `seed` | 2026 | master seed |
| `tx_impairment`, `rx_impairment` | `{"type": "none"}` | impairment dicts |
| `block_length` | `None` | N; first symbol of each block is a pilot |
| `pilot_symbol` | `(1+1j)/sqrt(2)` | unit-energy pilot |
| `min_bit_errors`, `max_symbols` | `None` | keep simulating until enough bit errors, up to `max_symbols` |
| `keep_samples` | `False` | return `index, x, y, bits, bits_hat` |

`cfg.with_updates(**changes)` returns a modified copy. `generic_tx(kappa)`, `generic_rx(kappa)` build impairment dicts.

### `modulation.py` (Member 1)
- `generate_bits(num_bits, rng) -> bits`
- `get_constellation(modulation) -> (points, bit_labels)`
- `modulate(bits, modulation) -> symbols`

### `tx_impairment.py` (Member 1)
- `apply_tx_impairment(x, impairment_cfg, rng, ctx=None) -> x_out`

### `channel.py` (Member 2)
- `snr_db_to_noise_var(snr_db) -> sigma2`
- `add_awgn(x, snr_db, rng) -> y`

### `rx_impairment.py` (Member 2)
- `apply_rx_impairment(y, impairment_cfg, rng, ctx=None) -> y_out`

### `detection.py` (Member 2)
- `detect_symbols(y, constellation) -> indices`
- `demodulate(indices, bits_per_symbol) -> bits_hat`

### `metrics.py` (Member 3)
- `calculate_ber(bits, bits_hat)`
- `calculate_evm(y, x, compensate_gain=False)`: ratio, not %
- `calculate_alpha(y, x)`, `calculate_sndr(y, x)`: linear
- `calculate_achievable_rate(sndr, block_length=None)`
- `MetricAccumulator(num_groups)`: streaming alpha / SNDR / EVM over batches, optionally per group (block position)

### `theory.py` (Member 3)
`ber_awgn(modulation, snr_db)` (exact for Gray square QAM), `sndr_generic(snr_db, kappa)`, `sndr_ceiling`, `rate_ceiling`, `transition_snr_db`, `db_to_linear`, `linear_to_db`.

### `rng.py` (Member 3)
`make_streams(seed, snr_db)` gives four independent generators `bits`, `noise`, `tx`, `rx`, keyed by the SNR value. Changing the SNR grid does not change other points; switching an impairment on does not change the bits or the noise. Results are reproducible for the same `seed` and `batch_size`.

### `blocks.py` (Member 3)
`BlockLayout(block_length, pilot_symbol)`: `block_index(n)`, `position(n)`, `is_pilot(n)`, `is_data(n)`, `pilot_indices(n)`, `pilot_of(n)`, `data_fraction`. Batches always end on block boundaries.

### `simulation.py` (Member 3)
- `run_simulation(cfg, modulation, snr_db) -> dict`: `ber, evm, sndr, rate, alpha, num_symbols, num_bits, num_bit_errors`; with blocks also `sndr_per_position, evm_per_position, alpha_per_position` (position 0 is NaN); with `keep_samples` also `samples`.
- `run_snr_sweep(cfg, modulation, verbose=False) -> dict` of arrays over `cfg.snr_db`, plus `sndr_db`.
- `run_all(cfg) -> {modulation: sweep}`

## Slot context

Both impairment slots receive `ctx` (`SlotContext`):

| Attribute | Meaning |
|---|---|
| `index` | absolute symbol indices of the batch, increasing, continuous across batches |
| `start_index` | `index[0]` |
| `block_index`, `position`, `is_pilot` | block bookkeeping (`None` / all `False` without blocks) |
| `layout` | `BlockLayout` or `None` |
| `x` | clean transmitted symbols (genie receivers, checks) |
| `snr_db`, `noise_var` | current point |
| `state` | dict that persists across batches of one SNR point, separate for TX and RX |

A Wiener phase-noise model stores its last phase in `ctx.state` and continues the walk in the next batch.

## Extension points
New impairments are new `type` values in `apply_tx_impairment` (PA) and `apply_rx_impairment` (ADC, phase noise). No other module needs to change.

## Rules
- Change an interface only through a PR that also updates this file.
- Keep source code in `src/`; the notebook only imports and plots.
