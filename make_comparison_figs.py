"""Comparison figures for S1 (classical baselines) vs S2 (neural receiver).
Reads results/s1/s1_results.json and results/s2/s2_results_<tag>.json, writes results/comparison/."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TAG = sys.argv[1] if len(sys.argv) > 1 else "w32b2"
S1 = json.load(open("results/s1/s1_results.json"))
S2 = json.load(open(f"results/s2/s2_results_{TAG}.json"))
OUT = "results/comparison"; os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- style
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
RX = {  # key: (label, color, marker, linestyle)
    "perfect_csi": ("Perfect CSI (bound)", INK2, None, (0, (4, 3))),
    "ls_nn":       ("LS + nearest",        "#eda100", "s", "-"),
    "ls_lin":      ("LS + linear",         "#1baf7a", "^", "-"),
    "lmmse":       ("LMMSE (genie stats)", "#eb6834", "o", "-"),
    "neural":      ("Neural RX",           "#2a78d6", "D", "-"),
}
ORDER = ["perfect_csi", "ls_nn", "ls_lin", "lmmse", "neural"]
SCEN = {"tdla_slow": "TDL-A, 3 m/s\n(low delay spread, slow)",
        "tdlc_slow": "TDL-C, 3 m/s\n(high delay spread, slow)",
        "tdlc_fast": "TDL-C, 33 m/s\n(high delay spread, ~120 km/h)"}
SCEN_SHORT = {"tdla_slow": "TDL-A slow", "tdlc_slow": "TDL-C slow", "tdlc_fast": "TDL-C fast"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.size": 10.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11.5,
})


def curve(sc, rx):
    if rx == "neural":
        return np.array(S2["ebno_db"]), np.array(S2["curves"][sc]["bler"])
    return np.array(S1["ebno_db"]), np.array(S1["curves"][sc][rx]["bler"])


def snr_at(ebno, bler, target=0.1):
    """log-linear interpolation of the first crossing of `target`."""
    for i in range(len(bler) - 1):
        a, b = bler[i], bler[i + 1]
        if a >= target > b and b > 0:
            t = (np.log10(target) - np.log10(a)) / (np.log10(b) - np.log10(a))
            return ebno[i] + t * (ebno[i + 1] - ebno[i])
    return np.nan


req = {sc: {rx: snr_at(*curve(sc, rx)) for rx in ORDER} for sc in SCEN}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=220, bbox_inches="tight")
    plt.close(fig)


# ================================================================ Fig 1: BLER curves, 3 panels
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
for ax, sc in zip(axes, SCEN):
    for rx in ORDER:
        x, y = curve(sc, rx)
        m = y > 0
        lab, col, mk, ls = RX[rx]
        hero = rx == "neural"
        ax.semilogy(x[m], y[m], color=col, marker=mk, ls=ls, lw=2.6 if hero else 1.8,
                    ms=7 if hero else 5.5, mec=SURF, mew=1.2, zorder=5 if hero else 3, label=lab)
    ax.axhline(0.1, color=MUTED, lw=1, ls=":", zorder=1)
    ax.text(0.3, 0.115, "10 % BLER target", color=INK2, fontsize=8.5, va="bottom")
    ax.set_title(SCEN[sc], fontsize=10.5, pad=8)
    ax.set_xlabel("$E_b/N_0$ (dB)")
    ax.set_ylim(1e-3, 1.3); ax.set_xlim(-0.5, 24.5); ax.set_xticks(range(0, 25, 4))
axes[0].set_ylabel("Block error rate (BLER)")
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.93), fontsize=10)
fig.suptitle("Coded BLER vs $E_b/N_0$: neural receiver vs classical receivers  (lower and further left is better)",
             y=0.995, fontsize=12.5, fontweight="bold")
save(fig, "fig1_bler_curves")

# ================================================================ Fig 2: Eb/N0 required for 10% BLER
fig, ax = plt.subplots(figsize=(10.5, 4.6))
scs = list(SCEN); n = len(ORDER); w = 0.15
for j, rx in enumerate(ORDER):
    lab, col, _, _ = RX[rx]
    xs = np.arange(len(scs)) + (j - (n - 1) / 2) * (w + 0.02)
    vals = [req[sc][rx] for sc in scs]
    for x, v in zip(xs, vals):
        if np.isnan(v):
            ax.bar(x, 23, w, color="none", edgecolor=col, hatch="////", lw=1.2)
            ax.text(x, 23.4, "never\nreaches\n10 %", ha="center", va="bottom", fontsize=7.5, color=INK2)
        else:
            ax.bar(x, v, w, color=col if rx != "perfect_csi" else "#c3c2b7",
                   edgecolor=INK2 if rx == "perfect_csi" else "none", lw=0.8,
                   label=lab if x == xs[0] else None)
            ax.text(x, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5,
                    color=INK, fontweight="bold" if rx == "neural" else "normal")
    if np.isnan(vals[0]):
        ax.bar(np.nan, 0, w, color=col, label=lab)
ax.set_xticks(range(len(scs))); ax.set_xticklabels([SCEN[s] for s in scs])
ax.set_ylabel("$E_b/N_0$ needed for 10 % BLER (dB)")
ax.set_ylim(0, 28); ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
ax.set_title("SNR needed to reach 10 % BLER  (lower is better)", pad=34, fontsize=12.5)
save(fig, "fig2_required_snr")

# ================================================================ Fig 3: neural gain vs each baseline
fig, ax = plt.subplots(figsize=(10.5, 4.4))
base = ["ls_nn", "ls_lin", "lmmse"]
for j, rx in enumerate(base):
    lab, col, _, _ = RX[rx]
    xs = np.arange(len(scs)) + (j - 1) * 0.26
    for x, sc in zip(xs, scs):
        g = req[sc][rx] - req[sc]["neural"]
        if np.isnan(g):
            ax.text(x, 0.1, "LS + nearest\nnever reaches\n10 % (error\nfloor)", ha="center",
                    va="bottom", fontsize=7.5, color=INK2)
            continue
        ax.bar(x, g, 0.24, color=col, label=f"vs {lab}" if sc == scs[0] else None)
        ax.text(x, g + (0.08 if g >= 0 else -0.08), f"{g:+.1f} dB", ha="center",
                va="bottom" if g >= 0 else "top", fontsize=9, color=INK)
ax.axhline(0, color=INK2, lw=1.1)
ax.set_xticks(range(len(scs))); ax.set_xticklabels([SCEN[s] for s in scs])
ax.set_ylabel("Neural RX gain at 10 % BLER (dB)")
ax.set_ylim(-1.6, 4.0); ax.grid(axis="x", visible=False)
ax.text(2.62, 3.75, "above 0: neural RX better", ha="right", fontsize=8.5, color=INK2)
ax.text(2.62, -1.5, "below 0: baseline better", ha="right", fontsize=8.5, color=INK2)
ax.legend(loc="upper left", ncol=3, fontsize=9.5, bbox_to_anchor=(0, 1.12))
ax.set_title("SNR saved by the neural receiver compared with each baseline", pad=34, fontsize=12.5)
fig.text(0.01, -0.06, "Note: LMMSE is given the exact channel statistics of each scenario (a genie-aided upper bound for a "
         "linear estimator); a practical LMMSE must estimate them.", fontsize=8.5, color=INK2)
save(fig, "fig3_neural_gain")

# ================================================================ Fig 4: share of LS->perfect gap closed
fig, ax = plt.subplots(figsize=(8.5, 3.6))
rows = []
for i, sc in enumerate(scs):
    ls_best = np.nanmin([req[sc]["ls_nn"], req[sc]["ls_lin"]])
    gap = ls_best - req[sc]["perfect_csi"]
    closed = (ls_best - req[sc]["neural"]) / gap * 100
    rows.append((sc, ls_best, req[sc]["perfect_csi"], req[sc]["neural"], closed))
    ax.barh(i, 100, 0.5, color="#ecebe6")
    ax.barh(i, closed, 0.5, color=RX["neural"][1])
    ax.text(closed + 1.5, i, f"{closed:.0f} %", va="center", fontsize=10, fontweight="bold")
    ax.text(99, i + 0.36, f"gap: best LS {ls_best:.1f} dB  →  perfect CSI {req[sc]['perfect_csi']:.1f} dB",
            ha="right", va="bottom", fontsize=8, color=INK2)
ax.set_yticks(range(len(scs))); ax.set_yticklabels([SCEN_SHORT[s] for s in scs])
ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of the LS-to-perfect-CSI gap closed by the neural RX (%)")
ax.grid(axis="y", visible=False)
ax.set_title("How much of the channel-estimation loss the neural receiver recovers", pad=12, fontsize=12)
save(fig, "fig4_gap_closed")

# ---------------------------------------------------------------- table
with open(os.path.join(OUT, "comparison_table.csv"), "w") as f:
    f.write("scenario," + ",".join(ORDER) + ",neural_gain_vs_best_ls_db,neural_gain_vs_lmmse_db,ls_gap_closed_pct\n")
    for (sc, ls_best, perf, neu, closed) in rows:
        f.write(sc + "," + ",".join(f"{req[sc][r]:.2f}" for r in ORDER)
                + f",{ls_best - neu:.2f},{req[sc]['lmmse'] - neu:.2f},{closed:.0f}\n")
print(open(os.path.join(OUT, "comparison_table.csv")).read())
