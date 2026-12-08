#!/usr/bin/env python3
"""
MSP step 5b: POST HOC checks of the one signal that stood out (fHR variability around arousals)
(needs the updated msp_step5_robustness.py and the other scripts in the same folder)

Everything here was designed AFTER the primary results were seen. It is exploratory and must be labelled post hoc.
The frozen plan and its four Holm-corrected tests are not touched.

Question: the chance-controlled change in fHR standard deviation (dSD) is positive around isolated spontaneous arousals
(+1.39 bpm, permutation p = 0.002) and around respiratory events with arousal but little desaturation (+1.30, p = 0.004), but not
around events with a desaturation of 3 pp or more. Is it robust, and could it be an artefact of the matching or of movement?

  A. Group estimates (mean [95% cluster-bootstrap CI]) of dSD and dMean under the analysis variations from step 5, plus the
     post hoc stage matching (REM / N3 / N1-N2).
  B. Strata of the two groups with the signal: REM vs NREM, supine vs other, a position change within [t0-30, t0+d+60] s
     (a movement proxy), and short vs long events (median split).
  C. Where the change comes from: event-only change (no control), change in the matched control windows (what fHR does on its
     own), and their difference (the chance-controlled response D).

Usage:
    python3 msp_step5b_arousal_checks.py --root ~/msp
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np  # noqa: E402
from msp_step4_analysis import GROUPS, SEED, group_mean_ci  # noqa: E402
from msp_step5_robustness import prepare, run_pipeline  # noqa: E402

NB = 500


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8, flush=True)


def ci(rows, key, rng):
    if len(rows) < 20:
        return None
    m, lo, hi = group_mean_ci([r[key] for r in rows], [r["id"] for r in rows], rng, NB)
    return m, lo, hi


def fmt(c):
    return "      (too few)    " if c is None else f"{c[0]:+5.2f} [{c[1]:+5.2f},{c[2]:+5.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    prep, _ = prepare(a_.root, a_.out)
    rng = np.random.default_rng(SEED)
    base = run_pipeline(prep, {})

    # ------------------------------------------------------------------ A
    section("A. dSD (bpm) by group under variations (mean [95% bootstrap CI]; chance-controlled)")
    configs = [("baseline (plan)", {}), ("no central events", {"no_central": True}), ("offset -2 s", {"a_shift": -2}),
               ("offset +2 s", {"a_shift": 2}), ("coverage 90%", {"cov_min": 0.9}), ("interpolate single gaps", {"interp": True}),
               ("POST HOC: 3 stage groups", {"stage_mode": 3})]
    runs = {}
    print(f"  {'analysis':26s} " + " ".join(f"{g:>20s}" for g in GROUPS))
    for name, cfg in configs:
        res = base if not cfg else run_pipeline(prep, cfg)
        runs[name] = res
        print(f"  {name:26s} " + " ".join(f"{fmt(ci([r for r in res if r['group'] == g], 'D_sd', rng)):>20s}" for g in GROUPS), flush=True)
    section("A2. dMean (bpm) by group under the same variations")
    print(f"  {'analysis':26s} " + " ".join(f"{g:>20s}" for g in GROUPS))
    for name, _ in configs:
        res = runs[name]
        print(f"  {name:26s} " + " ".join(f"{fmt(ci([r for r in res if r['group'] == g], 'D_mean', rng)):>20s}" for g in GROUPS))

    # ------------------------------------------------------------------ B
    section("B. Strata of the groups with the dSD signal (chance-controlled dSD; mean [95% CI]; n events)")
    for g in ("spont/NoHyp", "A+/NoHyp"):
        rows = [r for r in base if r["group"] == g]
        med = float(np.median([r["dur"] for r in rows]))
        strata = [("REM", lambda r: r["rem"] == 1), ("NREM", lambda r: r["rem"] == 0),
                  ("supine", lambda r: r["supine"] == 1), ("not supine", lambda r: r["supine"] == 0),
                  ("position change within -30/+d+60 s", lambda r: r["pos_near"] == 1),
                  ("no position change nearby", lambda r: r["pos_near"] == 0),
                  (f"event duration <= median ({med:.1f} s)", lambda r: r["dur"] <= med),
                  (f"event duration > median", lambda r: r["dur"] > med)]
        print(f"\n  group {g} (all: n={len(rows)}, {len({r['id'] for r in rows})} women)")
        for lab, fn in strata:
            sub = [r for r in rows if fn(r)]
            c = ci(sub, "D_sd", rng)
            print(f"    {lab:40s} n={len(sub):5d}  {fmt(c)}")

    # ------------------------------------------------------------------ C
    section("C. Event-only change, matched-control change, and their difference (mean [95% CI])")
    print("  event-only  = change in the event windows with no control (what a simple before/after analysis would give)")
    print("  control     = the same change measured in matched quiet windows (what happens by chance)")
    print("  D           = event-only minus control (the chance-controlled response used in the plan)\n")
    for lab, ek, ck, dk in (("dMean (bpm)", "raw_mean", "ctrl_mean", "D_mean"), ("dSD (bpm)", "raw_sd", "ctrl_sd", "D_sd")):
        print(f"  {lab}")
        print(f"    {'group':14s} {'n':>5s} | {'event-only':>20s} | {'control':>20s} | {'D':>20s}")
        for g in GROUPS:
            rows = [r for r in base if r["group"] == g]
            if not rows:
                continue
            print(f"    {g:14s} {len(rows):5d} | {fmt(ci(rows, ek, rng)):>20s} | {fmt(ci(rows, ck, rng)):>20s} | {fmt(ci(rows, dk, rng)):>20s}")
    print("\nDone. Copy the terminal output and send it to me. Remember: all of this is post hoc.")


if __name__ == "__main__":
    main()
