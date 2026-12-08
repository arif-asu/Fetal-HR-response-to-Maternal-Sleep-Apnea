#!/usr/bin/env python3
"""
MSP step 9: Figure 3 (forest plot with permutation null bands)
(needs the patched msp_step5_robustness.py and the other scripts in the same folder)

Why a new run: step 5 printed the permutation results but did not keep the 500 null values. This script repeats the same
permutation (same seeds, same pipeline, so it must reproduce step 5's numbers) and saves every null value, then draws

  A  the four pre-specified tests: estimate with its 95% model interval; for the SpO2 drop the slope is shown per 5 points
     (5 x the coefficient and its interval) so that it fits on the same axis as the arousal effect
  B  chance-controlled change in mean fHR by group (event-weighted mean, 95% cluster-bootstrap interval)
  C  the same for fHR standard deviation
  grey band behind every row: the 95% range of the permutation null (fHR shifted by 10-30 min, 500 runs)

Outputs in <out>: step9_null_values.csv (long format), step9_summary.csv (all numbers), step9_fig3.png and .pdf
The permutation takes about 4 minutes; later runs reuse step9_null_values.csv unless you pass --rerun.

Usage:
    python3 msp_step9_fig3.py --root ~/msp
"""
import argparse
import csv
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np  # noqa: E402
from msp_step4_analysis import GROUPS, SEED, group_mean_ci, holm, norm_p  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402

LABEL = {"spont/NoHyp": "Arousal only", "A+/NoHyp": "A+/NoHyp", "A+/Hyp": "A+/Hyp", "A-/Hyp": "A\u2212/Hyp", "A-/NoHyp": "A\u2212/NoHyp"}
ORDER = ["spont/NoHyp", "A+/NoHyp", "A+/Hyp", "A-/Hyp", "A-/NoHyp"]


def run_permutations(prep, nperm, path):
    null = defaultdict(list)
    t0 = time.time()
    for b in range(nperm):
        res = S5.run_pipeline(prep, {}, roll_rng=np.random.default_rng([SEED, 9000 + b]))
        fp = S5.fit_primary(res)
        if fp is None:
            continue
        null["ar_mean"].append(fp["D_mean"]["ar"][0])
        null["dr_mean"].append(fp["D_mean"]["dr"][0])
        null["ar_sd"].append(fp["D_sd"]["ar"][0])
        null["dr_sd"].append(fp["D_sd"]["dr"][0])
        gm = S5.group_means(res)
        for g in GROUPS:
            null[f"{g}|mean"].append(gm[g][0])
            null[f"{g}|sd"].append(gm[g][1])
        if b == 0:
            print(f"  first permutation {time.time() - t0:.1f} s -> about {(time.time() - t0) * nperm / 60:.0f} min in total", flush=True)
        elif (b + 1) % 100 == 0:
            print(f"  ... {b + 1}/{nperm} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stat", "run", "value"])
        for k, v in null.items():
            for i, x in enumerate(v):
                w.writerow([k, i, f"{x:.6f}"])
    return null


def load_null(path):
    null = defaultdict(list)
    for r in csv.DictReader(open(path)):
        null[r["stat"]].append(float(r["value"]))
    return null


def pperm(obs, v):
    v = np.asarray(v)
    return float((1 + np.sum(np.abs(v) >= abs(obs))) / (1 + len(v)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--nperm", type=int, default=500)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--rerun", action="store_true")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    prep, _ = S5.prepare(a_.root, a_.out)
    base = S5.run_pipeline(prep, {})
    bp = S5.fit_primary(base)
    print(f"baseline: {bp['n']} respiratory events, {bp['G']} women; "
          f"dMean arousal {bp['D_mean']['ar'][0]:+.2f}, drop {bp['D_mean']['dr'][0]:+.2f}; dSD arousal {bp['D_sd']['ar'][0]:+.2f}, drop {bp['D_sd']['dr'][0]:+.2f}")
    print("  (must equal step 4/5: +0.16, +0.17; +1.10, -0.07)")
    p_null = os.path.join(a_.out, "step9_null_values.csv")
    if os.path.exists(p_null) and not a_.rerun:
        print(f"using saved null values: {p_null}")
        null = load_null(p_null)
    else:
        print(f"running {a_.nperm} permutations ...")
        null = run_permutations(prep, a_.nperm, p_null)
    n_null = len(null["ar_mean"])

    # primary: model estimates, Wald p, Holm
    prim = []
    for key, outc, term, lab, scale in (("ar_mean", "D_mean", "ar", "Arousal \u2192 mean fHR", 1.0),
                                       ("ar_sd", "D_sd", "ar", "Arousal \u2192 fHR SD", 1.0),
                                       ("dr_mean", "D_mean", "dr", "Drop per 5 pp \u2192 mean fHR", 5.0),
                                       ("dr_sd", "D_sd", "dr", "Drop per 5 pp \u2192 fHR SD", 5.0)):
        est, se = bp[outc][term]
        v = np.array(null[key])
        prim.append({"key": key, "label": lab, "est": est * scale, "lo": (est - 1.96 * se) * scale, "hi": (est + 1.96 * se) * scale,
                     "nlo": float(np.percentile(v, 2.5)) * scale, "nhi": float(np.percentile(v, 97.5)) * scale,
                     "p_wald": norm_p(est / se), "p_perm": pperm(est, v)})
    order_for_holm = ["ar_mean", "dr_mean", "ar_sd", "dr_sd"]
    adj = dict(zip(order_for_holm, holm(np.array([next(x for x in prim if x["key"] == k)["p_wald"] for k in order_for_holm]))))
    for x in prim:
        x["p_holm"] = float(adj[x["key"]])

    # groups: event-weighted means with cluster bootstrap
    rng = np.random.default_rng(SEED)
    grp = []
    for g in ORDER:
        rows = [r for r in base if r["group"] == g]
        if not rows:
            continue
        w = [r["id"] for r in rows]
        for key, outc in (("mean", "D_mean"), ("sd", "D_sd")):
            m, lo, hi = group_mean_ci([r[outc] for r in rows], w, rng, a_.boot)
            v = np.array(null[f"{g}|{key}"])
            grp.append({"group": g, "outcome": key, "n": len(rows), "women": len(set(w)), "est": m, "lo": lo, "hi": hi,
                        "nlo": float(np.percentile(v, 2.5)), "nhi": float(np.percentile(v, 97.5)), "p_perm": pperm(m, v)})

    print(f"\n{'primary test':42s} {'estimate':>9s} {'95% CI (model)':>20s} {'null 95% range':>18s} {'Wald p':>8s} {'Holm p':>8s} {'perm p':>8s}")
    for x in prim:
        print(f"{x['label']:42s} {x['est']:+9.2f} [{x['lo']:+7.2f},{x['hi']:+7.2f}] [{x['nlo']:+6.2f},{x['nhi']:+6.2f}] "
              f"{x['p_wald']:8.4f} {x['p_holm']:8.4f} {x['p_perm']:8.3f}")
    print("  (the SpO2 rows are 5 x the per-point coefficient; Step 4 prints the per-point values)")
    print(f"\n{'group / outcome':26s} {'events':>6s} {'women':>5s} {'estimate':>9s} {'95% CI (bootstrap)':>20s} {'null 95% range':>18s} {'perm p':>8s}")
    for x in grp:
        print(f"{LABEL[x['group']] + ' / ' + x['outcome']:26s} {x['n']:6d} {x['women']:5d} {x['est']:+9.2f} "
              f"[{x['lo']:+7.2f},{x['hi']:+7.2f}] [{x['nlo']:+6.2f},{x['nhi']:+6.2f}] {x['p_perm']:8.3f}")
    print(f"\n{n_null} permutations. Compare the perm p and null ranges with step 5 (they must agree: same seeds).")

    p_sum = os.path.join(a_.out, "step9_summary.csv")
    with open(p_sum, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "label", "outcome", "events", "women", "estimate", "ci_lo", "ci_hi", "null_lo", "null_hi", "p_perm", "p_holm"])
        for x in prim:
            w.writerow(["A", x["label"], "", bp["n"], bp["G"], f"{x['est']:.4f}", f"{x['lo']:.4f}", f"{x['hi']:.4f}",
                        f"{x['nlo']:.4f}", f"{x['nhi']:.4f}", f"{x['p_perm']:.4f}", f"{x['p_holm']:.4f}"])
        for x in grp:
            w.writerow(["B" if x["outcome"] == "mean" else "C", LABEL[x["group"]], x["outcome"], x["n"], x["women"], f"{x['est']:.4f}",
                        f"{x['lo']:.4f}", f"{x['hi']:.4f}", f"{x['nlo']:.4f}", f"{x['nhi']:.4f}", f"{x['p_perm']:.4f}", ""])
    print(f"numbers: {p_sum}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: figure skipped (step9_summary.csv has every number)")
        return
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    fig = plt.figure(figsize=(7.2, 3.2))

    def _ax(x, w):  # explicit placement in inches: room for the row labels of A and B only
        return fig.add_axes([x / 7.2, 0.55 / 3.2, w / 7.2, 2.25 / 3.2])

    axes = [_ax(1.40, 1.40), _ax(4.10, 1.35), _ax(5.65, 1.35)]

    def draw(ax, items, labels, xlabel, title, ptxt):
        ypos = list(range(len(items)))[::-1]
        for y, x in zip(ypos, items):
            ax.add_patch(plt.Rectangle((x["nlo"], y - 0.32), x["nhi"] - x["nlo"], 0.64, color="#DDDDDD", linewidth=0, zorder=1))
            ax.plot([x["lo"], x["hi"]], [y, y], color="#4C78A8", linewidth=1.4, zorder=2)
            ax.plot([x["est"]], [y], "o", color="#4C78A8", markersize=3.6, zorder=3)
        ax.axvline(0, color="k", linewidth=0.6, zorder=0)
        ax.set_yticks(ypos)
        ax.set_yticklabels(labels)
        ax.set_ylim(-0.7, len(items) - 0.3)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=7.5)
        xmax = max(max(abs(x["lo"]), abs(x["hi"]), abs(x["nlo"]), abs(x["nhi"])) for x in items) * 1.15
        ax.set_xlim(-xmax, xmax)
        for y, x in zip(ypos, items):
            ax.text(xmax * 0.97, y + 0.36, ptxt(x), ha="right", va="bottom", fontsize=5.8, color="#555555", zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92))

    draw(axes[0], prim, [x["label"] for x in prim], "change (bpm)", "A  Pre-specified tests",
         lambda x: f"perm p {x['p_perm']:.2f}, Holm " + (f"{x['p_holm']:.2f}" if x["p_holm"] >= 0.005 else "<0.01"))
    for ax, key, title in ((axes[1], "mean", "B  Mean fHR by group"), (axes[2], "sd", "C  fHR SD by group")):
        items = [x for x in grp if x["outcome"] == key]
        draw(ax, items, [f"{LABEL[x['group']]} ({x['n']:,})" for x in items], "change (bpm)", title,
             lambda x: f"perm p {x['p_perm']:.3f}" if x["p_perm"] >= 0.01 else f"perm p {x['p_perm']:.3f}")
        if key == "sd":
            ax.set_yticklabels([])
    for ext in ("png", "pdf"):
        p = os.path.join(a_.out, f"step9_fig3.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
        print(f"figure: {p}")
    print("\nDone. Copy the terminal output and send it to me; open the PNG yourself.")


if __name__ == "__main__":
    main()
