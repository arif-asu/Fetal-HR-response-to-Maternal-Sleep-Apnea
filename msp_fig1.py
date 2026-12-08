#!/usr/bin/env python3
"""
Figure 1 of the paper (no signal data are read; only the tables the earlier steps wrote)

  A  event funnel for respiratory events (4,466 annotated -> 866 analysed); the labels are shortened in the figure
  B  time-axis evidence 1: 2 x (span of valid heart-rate samples) / recording length, one value per woman.
     0.5 Hz stored under a 1 Hz header gives about 1; a true 1 Hz series that covers the whole night would give about 2.
  C  time-axis evidence 2: correlation of the maternal heart rate (MHR2) with the oximeter pulse when sample i is placed at
     i seconds (header, 1 Hz) or at 2i seconds (0.5 Hz); points above the diagonal favour 0.5 Hz
  The paper figure is one row of three panels (A to C). The alignment offset a of the 0.5 Hz mapping (time = 2i + a) in the
  analysed women whose pulse match was good (r >= 0.5) is drawn separately for the supplement (<name>_supp_offsets).

It also prints the funnel of the arousal-only group and the numbers behind panels B to D, for the paper's text.

Needs (in msp_inventory_out): step3a_events.csv, step3c_final_events.csv, step4_event_outcomes.csv, step2c_axis_check.csv
Usage:
    python3 msp_fig1.py
"""
import argparse
import csv
import os
import statistics as st


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def funnel(rows, final_label, final_rows):
    steps = [("Annotated", lambda r: True),
             ("Woman not NSRR-flagged", lambda r: r["flagged"] == "0"),
             ("In sleep", lambda r: r["in_sleep"] == "1"),
             ("Isolated", lambda r: r["isolated"] == "1"),
             ("No artifact, no HR_Lag", lambda r: r["artifact"] == "0" and r["hr_lag"] == "0"),
             ("fHR coverage \u2265 80%", lambda r: r["cov_ok"] == "1")]
    out, cur = [], rows
    for lab, fn in steps:
        cur = [r for r in cur if fn(r)]
        out.append((lab, len(cur), len({r["id"] for r in cur})))
    return out, [(final_label, len(final_rows), len({r["id"] for r in final_rows}))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--name", default="fig1")
    a = ap.parse_args()

    ev = read(os.path.join(a.out, "step3a_events.csv"))
    s3c = read(os.path.join(a.out, "step3c_final_events.csv"))
    s4 = read(os.path.join(a.out, "step4_event_outcomes.csv"))
    ax_rows = [r for r in read(os.path.join(a.out, "step2c_axis_check.csv")) if r["r_scale2"] != ""]

    resp, resp_final = funnel([r for r in ev if r["kind"] == "resp"], "\u2265 3 matched controls", [r for r in s4 if r["kind"] == "resp"])
    f_all = resp + resp_final
    print("Funnel, respiratory events (events, women):")
    prev = None
    for lab, n, w in f_all:
        print(f"  {lab:28s} {n:6d} {w:4d}" + (f"   lost {prev - n}" if prev is not None else ""))
        prev = n
    ar, _ = funnel([r for r in ev if r["kind"] == "arousal"], "", [])
    ar_extra = [("SpO2 drop < 3 pp (arousal-only group)", len([r for r in s3c if r["group"] == "spont/NoHyp"]),
                 len({r["id"] for r in s3c if r["group"] == "spont/NoHyp"})),
                (">= 3 matched controls", len([r for r in s4 if r["group"] == "spont/NoHyp"]),
                 len({r["id"] for r in s4 if r["group"] == "spont/NoHyp"}))]
    print("\nFunnel, isolated spontaneous arousals (events, women):")
    prev = None
    for lab, n, w in ar + ar_extra:
        print(f"  {lab:40s} {n:6d} {w:4d}" + (f"   lost {prev - n}" if prev is not None else ""))
        prev = n

    ratio = [float(r["ratio_2span_edf"]) for r in ax_rows]
    r1 = [float(r["r_scale1"]) for r in ax_rows]
    r2 = [float(r["r_scale2"]) for r in ax_rows]
    verdict = [r["verdict"] for r in ax_rows]
    cohort = [r for r in ax_rows if r["nsrr_flagged"] == "0"]
    used = [int(r["a_scale2"]) for r in cohort if float(r["r_scale2"]) >= 0.5]
    print(f"\nPanel B: {len(ratio)} women; ratio median {st.median(ratio):.2f}, min {min(ratio):.2f}, max {max(ratio):.2f}")
    print(f"Panel C: scale 2 clear verdict {sum(v == 'scale 2' for v in verdict)}, unclear {sum(v != 'scale 2' for v in verdict)}; "
          f"r median scale 1 {st.median(r1):.2f}, scale 2 {st.median(r2):.2f}; scale 2 higher in {sum(y > x for x, y in zip(r1, r2))} of {len(r1)}")
    print(f"Panel D: analysed women {len(cohort)}, with r >= 0.5: {len(used)}; offset a median {st.median(used):.0f} s, "
          f"range {min(used)} to {max(used)} s")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib is not installed: figure skipped (the numbers above are all it would show)")
        return
    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    from matplotlib.ticker import MaxNLocator
    short = ["Annotated", "Not flagged", "In sleep", "Isolated", "No artifact/lag", "fHR \u2265 80%", "\u2265 3 controls"]

    def panel_a(a_):
        counts = [x[1] for x in f_all][::-1]
        women = [x[2] for x in f_all][::-1]
        labels = short[::-1]
        a_.barh(range(len(labels)), counts, color="#4C78A8", height=0.7)
        for i, (n, w) in enumerate(zip(counts, women)):
            a_.text(n + max(counts) * 0.02, i, f"{n:,} ({w})", va="center", fontsize=6.5)
        a_.set_yticks(range(len(labels)))
        a_.set_yticklabels(labels)
        a_.set_xlim(0, max(counts) * 1.6)
        a_.set_xlabel("respiratory events (women)")
        a_.set_title("A  Event funnel", loc="left", fontweight="bold", fontsize=7.5)

    def panel_b(b_):
        bins = [i * 0.05 for i in range(0, 46)]
        b_.hist(ratio, bins=bins, color="#4C78A8")
        b_.axvline(1.0, color="k", linestyle="--", linewidth=0.8)
        b_.axvline(2.0, color="#E45756", linestyle="--", linewidth=0.8)
        ymax = b_.get_ylim()[1]
        b_.text(0.88, ymax * 0.93, "0.5 Hz\nstored", fontsize=6.5, va="top", ha="right")
        b_.text(1.93, ymax * 0.93, "true 1 Hz\nwould be", fontsize=6.5, va="top", ha="right", color="#E45756")
        b_.set_xlim(0, 2.25)
        b_.set_xlabel("2 \u00d7 valid span / recording length")
        b_.set_ylabel("women")
        b_.yaxis.set_major_locator(MaxNLocator(integer=True))
        b_.set_title(f"B  Series length (n = {len(ratio)})", loc="left", fontweight="bold", fontsize=7.5)

    def panel_c(c_):
        clear = [i for i, v in enumerate(verdict) if v == "scale 2"]
        unc = [i for i, v in enumerate(verdict) if v != "scale 2"]
        c_.scatter([r1[i] for i in clear], [r2[i] for i in clear], s=6, color="#4C78A8", label=f"2-s scale clear ({len(clear)})")
        c_.scatter([r1[i] for i in unc], [r2[i] for i in unc], s=10, color="#F58518", label=f"unclear ({len(unc)})")
        lim = max(max(r1), max(r2), 0.1) * 1.05
        c_.plot([0, lim], [0, lim], color="grey", linewidth=0.7)
        c_.set_xlim(0, lim)
        c_.set_ylim(0, lim)
        c_.set_xlabel("r with oximeter pulse, 1-s scale")
        c_.set_ylabel("r, 2-s scale (0.5 Hz)")
        c_.legend(frameon=False, loc="lower right", fontsize=6.5)
        c_.set_title("C  Pulse match", loc="left", fontweight="bold", fontsize=7.5)

    def panel_d(d_):
        lo, hi = min(used) - 1, max(used) + 1
        d_.hist(used, bins=[x - 0.5 for x in range(lo, hi + 2)], color="#4C78A8")
        d_.axvline(st.median(used), color="k", linestyle="--", linewidth=0.8)
        d_.set_xlabel("offset a (s), time = 2i + a")
        d_.set_ylabel("women")
        d_.yaxis.set_major_locator(MaxNLocator(integer=True))
        d_.set_title(f"Alignment offset (n = {len(used)}, r \u2265 0.5)", loc="left", fontweight="bold", fontsize=7)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    panel_a(ax[0])
    panel_b(ax[1])
    panel_c(ax[2])
    fig.tight_layout(w_pad=1.0)
    for ext in ("png", "pdf"):
        p_ = os.path.join(a.out, f"{a.name}.{ext}")
        fig.savefig(p_, dpi=300 if ext == "png" else None)
        print(f"figure (paper, one row of three panels): {p_}")
    fig2, d_ax = plt.subplots(figsize=(3.4, 2.4))
    panel_d(d_ax)
    fig2.tight_layout()
    for ext in ("png", "pdf"):
        p_ = os.path.join(a.out, f"{a.name}_supp_offsets.{ext}")
        fig2.savefig(p_, dpi=300 if ext == "png" else None)
        print(f"figure (supplement, offsets): {p_}")


if __name__ == "__main__":
    main()
