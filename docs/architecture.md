# Architecture and Module Interfaces

Convention: all signal arrays are 1-D `numpy` arrays. Symbols are `complex128`, bits are `uint8` (0/1), SNR is in dB unless stated. Every random function takes a `numpy.random.Generator` (`rng`) so results are reproducible.

## Pipeline

```
generate_bits -> modulate -> apply_tx_impairment -> add_awgn -> apply_rx_impairment
   -> detect_symbols -> demodulate -> calculate_ber
                     \-> calculate_evm / calculate_sndr / calculate_achievable_rate
```

Models: AWGN `y = x + n`, `n ~ CN(0, sigma^2)`, `SNR = 1/sigma^2`. Generic hardware: `y = x + eta + n`, `eta ~ CN(0, kappa^2)`.
Metrics: `alpha = E[y x*] / E[|x|^2]`, `d = y - alpha x`, `SNDR = |alpha|^2 / E[|d|^2]`, `rate = log2(1 + SNDR)`.

## Modules

### `config.py` (Member 3)
Central settings (a dataclass or dict): modulation list (`QPSK`, `16QAM`, `64QAM`), SNR range (-5 to 40 dB, step 1 dB), symbols per SNR point (>= 100000), seed, TX/RX impairment settings (`type`, params, `kappa` in 0.01 to 0.175), block length N (default: one block).

### `modulation.py` (Member 1)
- `generate_bits(num_bits, rng) -> bits`
- `get_constellation(modulation) -> (points, bit_labels)`: normalized points and Gray bit labels per point
- `modulate(bits, modulation) -> symbols`: length `len(bits) / bits_per_symbol`

### `tx_impairment.py` (Member 1)
- `apply_tx_impairment(x, impairment_cfg, rng) -> x_out`: same shape as `x`. `"none"` returns `x` unchanged; `"generic"` adds `eta ~ CN(0, kappa^2)`.

### `channel.py` (Member 2)
- `snr_db_to_noise_var(snr_db) -> sigma2`
- `add_awgn(x, snr_db, rng) -> y`

### `rx_impairment.py` (Member 2)
- `apply_rx_impairment(y, impairment_cfg, rng) -> y_out`: same shape as `y`; `"none"` passes through.

### `detection.py` (Member 2)
- `detect_symbols(y, modulation) -> x_hat`: nearest constellation point
- `demodulate(x_hat, modulation) -> bits_hat`

### `metrics.py` (Member 3)
- `calculate_ber(bits, bits_hat) -> float`
- `calculate_evm(y, x) -> float`: RMS error relative to RMS of `x`, as a ratio (not %)
- `calculate_sndr(y, x) -> float`: linear scale, via `alpha` fit
- `calculate_achievable_rate(sndr) -> float`: bits per channel use

### `simulation.py` (Member 3)
- `run_simulation(cfg, modulation, snr_db) -> dict` with keys `ber`, `evm`, `sndr`, `rate`, plus `num_symbols`, `num_bit_errors`
- `run_snr_sweep(cfg, modulation) -> dict` of arrays over the SNR range

Both keep a chronological symbol index (and block index) so later phase-noise work can use position within a block.

## Extension points
Future impairments plug into `apply_tx_impairment` (PA) and `apply_rx_impairment` (ADC, phase noise) by adding new `type` values in the config. No other module should need to change.

## Rules
- Change an interface only through a PR that also updates this file.
- Keep source code in `src/`; the notebook only imports and plots.
