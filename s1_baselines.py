"""
S1 - Classical baselines: BER/BLER vs Eb/N0 for
     perfect CSI (upper bound), LS + nearest-neighbour, LS + linear, LMMSE
     across several 3GPP TDL scenarios.

Usage:
    python s1_baselines.py                 # full run (use a GPU / Colab)
    python s1_baselines.py --quick         # few-minute CPU smoke test
    python s1_baselines.py --scenarios tdlc_slow --receivers lmmse perfect_csi
Outputs (in --out, default results/s1/):
    s1_results.json, s1_<scenario>.png, s1_summary.csv (Eb/N0 needed for 10% BLER)
"""
import argparse, json, os, time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace

from sionna.phy.utils import sim_ber
from common import SysCfg, Link, set_seed

# Scenario name -> overrides on SysCfg. Speeds: 3 m/s ~ pedestrian, 33 m/s ~ 120 km/h.
SCENARIOS = {
    "tdla_slow": dict(tdl_model="A", delay_spread=100e-9, speed=3.0),
    "tdlc_slow": dict(tdl_model="C", delay_spread=300e-9, speed=3.0),
    "tdlc_fast": dict(tdl_model="C", delay_spread=300e-9, speed=33.0),
}
LABELS = {"perfect_csi": "Perfect CSI", "ls_nn": "LS + nearest", "ls_lin": "LS + linear",
          "lmmse": "LMMSE"}
STYLES = {"perfect_csi": "k--", "ls_nn": "C1-o", "ls_lin": "C2-s", "lmmse": "C0-^", "neural": "C3-D"}


def snr_at_bler(ebno, bler, target=0.1):
    """Linear interpolation (in log-BLER) of the Eb/N0 where BLER crosses target."""
    ebno, bler = np.asarray(ebno), np.asarray(bler)
    for i in range(len(bler) - 1):
        if bler[i] >= target > bler[i + 1] and bler[i + 1] > 0:
            l0, l1 = np.log10(bler[i]), np.log10(bler[i + 1])
            return float(ebno[i] + (np.log10(target) - l0) * (ebno[i + 1] - ebno[i]) / (l1 - l0))
        if bler[i] >= target and bler[i + 1] == 0:
            return float(ebno[i + 1])
    return float("nan")


def run(args):
    set_seed(args.seed)
    ebno = np.arange(args.ebno_min, args.ebno_max + 1e-9, args.ebno_step)
    os.makedirs(args.out, exist_ok=True)
    results = {"ebno_db": ebno.tolist(), "config": {}, "curves": {}}

    for sc in args.scenarios:
        cfg = replace(SysCfg(), **SCENARIOS[sc])
        results["config"][sc] = json.loads(cfg.to_json())
        results["curves"][sc] = {}
        for rx in args.receivers:
            print(f"\n=== {sc} | {rx} ===")
            link = Link(cfg, rx)
            t0 = time.time()
            with torch.no_grad():
                ber, bler = sim_ber(link, torch.tensor(ebno, dtype=torch.float32),
                                    batch_size=args.batch, max_mc_iter=args.max_iter,
                                    num_target_block_errors=args.target_block_errors,
                                    target_bler=args.stop_bler, verbose=not args.quiet)
            results["curves"][sc][rx] = {"ber": ber.cpu().numpy().tolist(),
                                         "bler": bler.cpu().numpy().tolist(),
                                         "runtime_s": time.time() - t0}
        save(results, args.out)
        plot_scenario(results, sc, args.out)
    write_summary(results, args.out)
    return results


def save(results, out):
    with open(os.path.join(out, "s1_results.json"), "w") as f:
        json.dump(results, f, indent=1)


def plot_scenario(results, sc, out, extra=None):
    """extra: optional dict {label: (ebno, ber, bler, style)} e.g. neural receiver curves."""
    ebno = results["ebno_db"]
    cfg = results["config"][sc]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for rx, c in results["curves"][sc].items():
        for ax, key in zip(axs, ["ber", "bler"]):
            y = np.array(c[key], dtype=float); y[y == 0] = np.nan
            ax.semilogy(ebno, y, STYLES.get(rx, "-"), label=LABELS.get(rx, rx), ms=4)
    for lab, (e, ber, bler, st) in (extra or {}).items():
        for ax, y in zip(axs, [ber, bler]):
            y = np.array(y, dtype=float); y[y == 0] = np.nan
            ax.semilogy(e, y, st, label=lab, ms=4)
    for ax, key in zip(axs, ["BER", "BLER"]):
        ax.set_xlabel(r"$E_b/N_0$ (dB)"); ax.set_ylabel(key); ax.grid(True, which="both", alpha=.3)
        ax.set_ylim(1e-4 if key == "BER" else 1e-3, 1)
    axs[1].axhline(0.1, color="grey", lw=.8, ls=":")
    axs[0].legend(fontsize=8)
    title = (f"TDL-{cfg['tdl_model']}, DS={cfg['delay_spread']*1e9:.0f} ns, v={cfg['speed']:.0f} m/s, "
             f"{2**cfg['num_bits_per_symbol']}-QAM, R={cfg['coderate']}, {cfg['fft_size']} SC, "
             f"{cfg['num_rx_ant']} RX ant")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fname = os.path.join(out, f"s1_{sc}.png" if not extra else f"s2_{sc}.png")
    fig.savefig(fname, dpi=150); plt.close(fig)
    print("saved", fname)


def write_summary(results, out):
    rows = ["scenario,receiver,ebno_db_at_10pct_bler,gap_to_perfect_csi_db"]
    for sc, curves in results["curves"].items():
        ref = snr_at_bler(results["ebno_db"], curves.get("perfect_csi", {}).get("bler", [1]))
        for rx, c in curves.items():
            s = snr_at_bler(results["ebno_db"], c["bler"])
            rows.append(f"{sc},{rx},{s:.2f},{s - ref:.2f}")
    path = os.path.join(out, "s1_summary.csv")
    open(path, "w").write("\n".join(rows) + "\n")
    print("\n".join(rows))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    p.add_argument("--receivers", nargs="+", default=list(LABELS), choices=list(LABELS))
    p.add_argument("--ebno-min", type=float, default=0.0)
    p.add_argument("--ebno-max", type=float, default=24.0)
    p.add_argument("--ebno-step", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--max-iter", type=int, default=200)
    p.add_argument("--target-block-errors", type=int, default=300)
    p.add_argument("--stop-bler", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/s1")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--quick", action="store_true", help="tiny run for CPU smoke tests")
    a = p.parse_args(argv)
    if a.quick:
        a.batch, a.max_iter, a.target_block_errors, a.ebno_step = 64, 4, 50, 4.0
    return a


if __name__ == "__main__":
    run(parse())
