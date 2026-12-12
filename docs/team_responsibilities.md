# Team Responsibilities

Work is split in three roughly equal parts. Each part prepares the owner for their later individual study.

## Member 1: PA / Transmitter
Branch: `feature/pa-transmitter`

Files: `src/modulation.py`, `src/tx_impairment.py`, `tests/test_modulation.py`, `tests/test_transmitter.py`

- Random bit generation and QAM mapping
- Gray coding for QPSK, 16-QAM, 64-QAM
- Constellation normalization, E[|x|^2] = 1
- Transmitter impairment interface and generic additive distortion (eta ~ CN(0, kappa^2))
- EVM validation (without noise, EVM must equal kappa)

Later: PA nonlinearity (Rapp model, IBO, predistortion).

## Member 2: ADC / Receiver
Branch: `feature/adc-receiver`

Files: `src/channel.py`, `src/rx_impairment.py`, `src/detection.py`, `tests/test_channel.py`, `tests/test_detection.py`

- Complex AWGN generation and SNR-to-variance conversion
- Receiver impairment interface (pass-through for now)
- Minimum-distance detection and Gray-coded demodulation
- BER calculation
- Validation against theoretical QPSK and 16-QAM AWGN BER curves

Later: ADC quantization.

## Member 3: Phase Noise / Simulation Framework
Branch: `feature/simulation-framework`

Files: `src/config.py`, `src/simulation.py`, `src/metrics.py`, `tests/test_metrics.py`

- Central configuration (modulation, SNR range, symbols, seeds, impairment settings)
- SNR sweep, seed management, data-size management
- Simulation orchestration and result collection
- EVM, SNDR, achievable-rate integration
- Block-length configuration and chronological symbol bookkeeping for future phase-noise work
- Integration of all modules; sets up the repo, folders and common interfaces first

Later: oscillator phase noise (Wiener process, pilots, decision-directed tracking).

## Shared
- `notebooks/common_pipeline_tests.ipynb`: all members contribute checks; it only calls `src/`.
- `README.md`, `docs/`: Member 3 maintains, everyone may propose changes via PR.

## Out of scope for this repo (for now)
Rapp PA model, IBO experiments, predistortion, actual ADC quantization, Wiener phase noise, pilot-based estimation, decision-directed tracking.

## The four checks every member must be able to explain
1. Ideal hardware: QPSK and 16-QAM BER match AWGN theory.
2. Generic model: measured SNDR matches SNR / (kappa^2 SNR + 1) for at least two kappa values.
3. Generic model: noiseless EVM equals kappa.
4. Rate ceiling: log2(1 + SNDR) approaches log2(1 + 1/kappa^2) at high SNR.
