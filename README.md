# Hardware Imperfections Simulator (Project EB2)

Shared simulator for **Project EB2: When Are Hardware Imperfections Limiting Communication Performance?**

A single-antenna link in complex baseband, one sample per symbol:

bits -> Gray-coded QAM -> TX impairment slot -> AWGN -> RX impairment slot -> min-distance detection -> BER / EVM / SNDR / achievable rate

Supported modulations: QPSK, 16-QAM, 64-QAM (normalized to E[|x|^2] = 1).

This repository is for the **common pipeline only**. Individual impairment studies (PA, ADC, phase noise) are added later through the TX/RX slots.

## Repository layout

```
hardware-imperfections-simulator/
    README.md
    requirements.txt
    .gitignore
    src/          source modules (see docs/architecture.md)
    tests/        unit tests
    notebooks/    execution and plots only, no duplicated source code
    docs/         architecture.md, team_responsibilities.md
```

## 1. Clone

```
git clone https://github.com/<your-org-or-user>/hardware-imperfections-simulator.git
cd hardware-imperfections-simulator
```

## 2. Branches

| Branch | Owner | Purpose |
|---|---|---|
| `main` | everyone (via PR only) | stable, always runnable |
| `feature/pa-transmitter` | Member 1 | modulation, TX impairment |
| `feature/adc-receiver` | Member 2 | channel, RX impairment, detection |
| `feature/simulation-framework` | Member 3 | config, simulation, metrics |

```
git fetch --all
git checkout feature/pa-transmitter        # switch to an existing branch
git checkout -b feature/my-new-branch      # create a new branch
git branch                                 # list local branches
```

## 3. Install dependencies

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Run the simulator

Run from the repository root (once `src/simulation.py` has been merged):

```
python -m src.simulation
```

Or open `notebooks/common_pipeline_tests.ipynb` for plots and the four required checks.

## 5. Run tests

```
pytest tests/
```

## 6. Submit changes (pull requests)

1. Work only on your own branch and your assigned files.
2. Commit small, with clear messages:
   ```
   git add <files>
   git commit -m "modulation: add Gray mapping for 16-QAM"
   ```
3. Update your branch with the latest `main` before opening a PR:
   ```
   git fetch origin
   git merge origin/main
   ```
4. Push and open a pull request into `main` on GitHub:
   ```
   git push -u origin <your-branch>
   ```
5. At least one teammate reviews the PR. Tests must pass before merging.
6. Never push directly to `main`. Do not change another member's files without telling them. If an interface must change, update `docs/architecture.md` in the same PR.

## Team

See `docs/team_responsibilities.md`.
