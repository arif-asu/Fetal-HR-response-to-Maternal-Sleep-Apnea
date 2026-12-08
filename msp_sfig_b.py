#!/usr/bin/env python3
"""
Supplement figure B (POST HOC): per-woman change in fHR spread around isolated arousals (arousal-only group)
(needs the patched msp_step5_robustness.py, msp_step5c_spike_check.py and the other scripts in the same folder)

Same pipeline, events and matched controls as steps 4 and 5d. For each woman with at least 5 isolated arousals the figure
shows the mean chance-controlled change of the spread of fHR (robust spread, 1.4826 x MAD, as dots; the plan's SD as open
diamonds), the women sorted by the robust change, with a thin interval of +-1.96 standard errors of her own events.
It prints the counts the abstract quotes; they must equal step 5d (59 of 71 positive for SD, 56 of 71 for the robust spread,
women's means 10th to 90th percentile -0.56 to +5.15 for SD).

Outputs in <out>: sfigB_per_woman.csv (participant-level, keep local), sfigB_per_woman.png and .pdf
Descriptive and post hoc: same data as the primary analysis, not a confirmatory result.

Usage:
    python3 msp_sfig_b.py --root ~/msp
"""
import argparse
import csv
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402
from msp_step5c_spike_check import make_wstats, spread_mad, spread_sd  # noqa: E402

GROUP = "spont/NoHyp"
MIN_EV = 5


def sign_test(npos, nneg):
    n = npos + nneg
    k = max(npos, nneg)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n))


def per_woman(prep, spread):
    original = S5.wstats
    try:
        S5.wstats = make_wstats(spread)
        res = S5.run_pipeline(prep, {})
    finally:
        S5.wstats = original
    by_w = defaultdict(list)
    for r in res:
        if r["group"] == GROUP:
            by_w[r["id"]].append(r["D_sd"])
    return {w: np.array(v) for w, v in by_w.items() if len(v) >= MIN_EV}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    prep, _ = S5.prepare(a_.root, a_.out)
    sd = per_woman(prep, spread_sd)
    rb = per_woman(prep, spread_mad)
    women = sorted(set(sd) & set(rb), key=lambda w: float(rb[w].mean()))
    m_sd = np.array([float(sd[w].mean()) for w in women])
    m_rb = np.array([float(rb[w].mean()) for w in women])
    se_rb = np.array([float(rb[w].std(ddof=1) / math.sqrt(len(rb[w]))) for w in women])
    n_ev = np.array([len(rb[w]) for w in women])

    print(f"\nGroup {GROUP}: women with at least {MIN_EV} isolated arousals: {len(women)} (events {int(n_ev.sum())})")
    for name, m in (("SD (the plan's measure)", m_sd), ("robust SD (1.4826 x MAD)", m_rb)):
        npos, nneg = int((m > 0).sum()), int((m < 0).sum())
        print(f"  {name:26s}: positive {npos} of {len(m)}, negative {nneg}; sign test p = {sign_test(npos, nneg):.4f}; "
              f"women's means median {np.median(m):+.2f}, 10th {np.percentile(m, 10):+.2f}, 90th {np.percentile(m, 90):+.2f}")
    print("  (must equal step 5d: SD 59 of 71, robust 56 of 71; SD 10th/90th percentile -0.56/+5.15)")

    os.makedirs(a_.out, exist_ok=True)
    p_csv = os.path.join(a_.out, "sfigB_per_woman.csv")
    with open(p_csv, "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["id", "n_events", "mean_change_sd", "mean_change_robust", "se_robust"])
        for w, n, a1, a2, s in zip(women, n_ev, m_sd, m_rb, se_rb):
            w_.writerow([w, int(n), f"{a1:.4f}", f"{a2:.4f}", f"{s:.4f}"])
    print(f"per-woman values (participant-level, keep local): {p_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: figure skipped (the CSV has everything needed to draw it)")
        return
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    x = np.arange(len(women))
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.axhline(0, color="k", linewidth=0.7)
    ax.vlines(x, m_rb - 1.96 * se_rb, m_rb + 1.96 * se_rb, color="#BBBBBB", linewidth=0.8, zorder=1)
    ax.scatter(x, m_sd, marker="D", s=14, facecolors="none", edgecolors="#E45756", linewidths=0.7, zorder=2,
               label="SD (the plan's measure)")
    ax.scatter(x, m_rb, s=12, color="#4C78A8", zorder=3, label="robust spread (1.4826 \u00d7 MAD)")
    ax.set_xlim(-1, len(women))
    ax.set_xticks([])
    ax.set_xlabel(f"women with at least {MIN_EV} isolated arousals (n = {len(women)}), ordered by the robust change")
    ax.set_ylabel("change in fHR spread\n(event minus controls, bpm)")
    npos_rb, npos_sd = int((m_rb > 0).sum()), int((m_sd > 0).sum())
    ax.text(0.015, 0.95, f"positive: robust {npos_rb} of {len(women)}, SD {npos_sd} of {len(women)}",
            transform=ax.transAxes, va="top", fontsize=7)
    ax.legend(frameon=False, loc="lower right", fontsize=6.5)
    ax.set_title("Per-woman change in fHR spread around isolated arousals (post hoc)", loc="left", fontweight="bold", fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        p = os.path.join(a_.out, f"sfigB_per_woman.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
        print(f"figure: {p}")
    print("\nPOST HOC. Done. Copy the terminal output and send it to me; open the PNG yourself.")


if __name__ == "__main__":
    main()
