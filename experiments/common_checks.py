import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import SimConfig, generic_tx
from src.simulation import run_simulation, run_snr_sweep
from src.theory import (ber_awgn, db_to_linear, linear_to_db, rate_ceiling, sndr_ceiling,
                        sndr_generic, transition_snr_db)

KAPPAS = (0.01, 0.05, 0.175)
COLORS = {0.01: "#1f77b4", 0.05: "#2ca02c", 0.175: "#d62728", "QPSK": "#1f77b4", "16QAM": "#d62728", "64QAM": "#2ca02c"}


def check1_ideal_ber(cfg, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    snr_fine = np.linspace(cfg.snr_db[0], cfg.snr_db[-1], 400)
    rows = []
    for m in ("QPSK", "16QAM"):
        res = run_snr_sweep(cfg.with_updates(tx_impairment={"type": "none"}, min_bit_errors=200, max_symbols=2_000_000), m)
        th = ber_awgn(m, res["snr_db"])
        ok = res["num_bit_errors"] >= 100
        dev = np.abs(res["ber"][ok] / th[ok] - 1)
        rows.append(f"| {m} | {ok.sum()} | {100 * dev.max():.1f} % | {100 * dev.mean():.1f} % | {res['ber'][ok].min():.1e} |")
        ax.semilogy(snr_fine, ber_awgn(m, snr_fine), color=COLORS[m], lw=1.5, label=f"{m} theory")
        ax.semilogy(res["snr_db"][res["ber"] > 0], res["ber"][res["ber"] > 0], "o", mfc="none", ms=4,
                    color=COLORS[m], label=f"{m} simulated")
    ax.set_ylim(1e-6, 1)
    ax.set_xlim(cfg.snr_db[0], 25)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("BER")
    ax.set_title("Check 1: ideal hardware, AWGN")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "check1_ideal_ber.png", dpi=150)
    plt.close(fig)
    head = ["## Check 1: ideal hardware BER vs AWGN theory", "",
            "| Modulation | points with >= 100 errors | max deviation | mean deviation | lowest BER compared |",
            "|---|---|---|---|---|"]
    return head + rows


def check2_and_4(cfg, out):
    runs = {(m, k): run_snr_sweep(cfg.with_updates(tx_impairment=generic_tx(k)), m)
            for m in ("QPSK", "16QAM", "64QAM") for k in KAPPAS}
    snr_fine = np.linspace(cfg.snr_db[0], cfg.snr_db[-1], 400)

    fig, (ax, axe) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(snr_fine, snr_fine, "k:", lw=1, label="SNDR = SNR")
    for k in KAPPAS:
        res = runs[("16QAM", k)]
        c = COLORS[k]
        ax.plot(snr_fine, linear_to_db(sndr_generic(snr_fine, k)), color=c, lw=1.5, label=fr"theory $\kappa$={k}")
        ax.plot(res["snr_db"], res["sndr_db"], "o", mfc="none", ms=4, color=c, label=fr"simulated $\kappa$={k}")
        ax.axhline(linear_to_db(sndr_ceiling(k)), color=c, ls="--", lw=0.8)
        axe.plot(res["snr_db"], res["sndr_db"] - linear_to_db(sndr_generic(res["snr_db"], k)), "o-", ms=3, lw=0.8, color=c)
    ax.set_ylabel("SNDR (dB)")
    ax.set_title("Check 2: generic model, 16-QAM (dashed: 1/$\\kappa^2$)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    axe.axhline(0, color="k", lw=0.8)
    axe.set_ylim(-0.12, 0.12)
    axe.set_xlabel("SNR (dB)")
    axe.set_ylabel("sim - theory (dB)")
    axe.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "check2_sndr_generic.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(snr_fine, np.log2(1 + db_to_linear(snr_fine)), "k:", lw=1, label="log2(1+SNR)")
    for k in KAPPAS:
        res = runs[("16QAM", k)]
        c = COLORS[k]
        ax.plot(snr_fine, np.log2(1 + sndr_generic(snr_fine, k)), color=c, lw=1.5)
        ax.plot(res["snr_db"], res["rate"], "o", mfc="none", ms=4, color=c, label=fr"simulated $\kappa$={k}")
        ax.axhline(rate_ceiling(k), color=c, ls="--", lw=0.8)
        ax.text(cfg.snr_db[-1] + 0.5, rate_ceiling(k), f"{rate_ceiling(k):.2f}", color=c, va="center", fontsize=8)
    ax.set_xlim(cfg.snr_db[0], cfg.snr_db[-1] + 3)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("rate (bit/symbol)")
    ax.set_title("Check 4: log2(1+SNDR) and ceilings log2(1+1/$\\kappa^2$)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "check4_rate_ceiling.png", dpi=150)
    plt.close(fig)

    lines = ["## Check 2: SNDR from the linear fit vs SNR/(kappa^2 SNR + 1)", "",
             "| Modulation | kappa | max error (dB) | mean error (dB) | alpha |", "|---|---|---|---|---|"]
    for (m, k), res in runs.items():
        err = np.abs(res["sndr_db"] - linear_to_db(sndr_generic(res["snr_db"], k)))
        a = np.abs(res["alpha"])
        lines.append(f"| {m} | {k} | {err.max():.3f} | {err.mean():.3f} | {a.min():.4f} to {a.max():.4f} |")
    lines += ["", f"Expected std of the estimate: 4.34 sqrt(1/n + 2/(n SNDR)) dB, about 0.037 dB at -5 dB and "
              f"0.014 dB at high SNR for n = {cfg.num_symbols:,}.", "",
              "## Check 4: rate ceiling", "",
              "| kappa | 1/kappa^2 | (dB) | ceiling log2(1+1/kappa^2) | simulated at max SNR (16-QAM) | gap | transition SNR (dB) |",
              "|---|---|---|---|---|---|---|"]
    for k in KAPPAS:
        res = runs[("16QAM", k)]
        lines.append(f"| {k} | {sndr_ceiling(k):.1f} | {linear_to_db(sndr_ceiling(k)):.2f} | {rate_ceiling(k):.3f} | "
                     f"{res['rate'][-1]:.3f} | {rate_ceiling(k) - res['rate'][-1]:.3f} | {transition_snr_db(k):.1f} |")
    return lines


def check3_noiseless_evm(cfg, out):
    kappas = np.array([0.01, 0.025, 0.05, 0.08, 0.125, 0.175])
    lines = ["## Check 3: noiseless EVM vs kappa", "", "| Modulation | kappa | measured EVM | error |", "|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot([0, 0.2], [0, 0.2], "k:", lw=1, label="EVM = $\\kappa$")
    for m, marker, size in (("QPSK", "o", 10), ("16QAM", "s", 7), ("64QAM", "^", 5)):
        evm = np.array([run_simulation(cfg.with_updates(tx_impairment=generic_tx(k)), m, np.inf)["evm"] for k in kappas])
        ax.plot(kappas, evm, marker, mfc="none", ms=size, color=COLORS[m], label=m)
        for k, e in zip(kappas, evm):
            lines.append(f"| {m} | {k} | {e:.5f} | {100 * (e / k - 1):+.2f} % |")
    ax.set_xlabel("$\\kappa$")
    ax.set_ylabel("measured EVM (no noise)")
    ax.set_title("Check 3: noiseless EVM")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "check3_noiseless_evm.png", dpi=150)
    plt.close(fig)
    return lines


def block_baseline(cfg, out, block_length=16, kappa=0.05):
    snrs = [10.0, 20.0, 30.0]
    res = run_snr_sweep(cfg.with_updates(snr_db=snrs, block_length=block_length, tx_impairment=generic_tx(kappa)), "16QAM")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    positions = np.arange(1, block_length)
    for j, s in enumerate(snrs):
        ax.plot(positions, linear_to_db(res["sndr_per_position"][j, 1:]), "o-", ms=4, label=f"SNR {s:.0f} dB")
        ax.axhline(linear_to_db(sndr_generic(s, kappa)), color="gray", ls="--", lw=0.8)
    ax.set_xlabel("position in block (0 = pilot)")
    ax.set_ylabel("SNDR (dB)")
    ax.set_title(fr"SNDR per block position, generic $\kappa$={kappa}, N={block_length}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(out / "blocks_sndr_per_position.png", dpi=150)
    plt.close(fig)
    lines = ["## Block bookkeeping baseline", "", "| SNR (dB) | SNDR per position min / max (dB) | theory (dB) | rate with (1-1/N) |", "|---|---|---|---|"]
    for j, s in enumerate(snrs):
        v = linear_to_db(res["sndr_per_position"][j, 1:])
        lines.append(f"| {s:.0f} | {v.min():.2f} / {v.max():.2f} | {linear_to_db(sndr_generic(s, kappa)):.2f} | {res['rate'][j]:.3f} |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/common_checks")
    parser.add_argument("--symbols", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = SimConfig(num_symbols=args.symbols, seed=args.seed)
    start = time.time()
    lines = [f"# Common core checks", "", f"SNR {cfg.snr_db[0]:.0f} to {cfg.snr_db[-1]:.0f} dB, "
             f"{cfg.num_symbols:,} symbols per point, seed {cfg.seed}.", ""]
    for step in (check1_ideal_ber, check2_and_4, check3_noiseless_evm, block_baseline):
        lines += step(cfg, out) + [""]
    lines.append(f"Runtime: {time.time() - start:.1f} s")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
