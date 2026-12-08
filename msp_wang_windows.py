#!/usr/bin/env python3
"""
POST HOC: do the results change with the windows of an earlier study?
(needs the patched msp_step5_robustness.py and the other scripts in the same folder; reads the fetal heart rate)

Wang et al. (2025, preprint) compared the 10 s before an event, the event itself and the 10 s after it. This script puts
the same windows on our events and our matched controls:
    pre    = [t0 - 10 s, t0]
    during = [t0, t0 + d]                  (d = duration of the event)
    post   = [t0 + d, t0 + d + 10 s]
and reports the change of the mean and of the standard deviation of fHR for  during - pre  and  post - pre,
  - event only (no controls, like the earlier study), and
  - event minus matched controls (our chance-controlled response D).
Event sets: (A) the isolated respiratory events of our analysis, with subsets by arousal and by measured hypoxia;
(N) respiratory events that are NOT isolated (clustered), same quality rules (in sleep, no artifact, no sync lag, woman not
flagged); (All) A and N together. Controls are drawn exactly as in step 4 (same woman, REM/NREM, posture, up to 10).
Eligibility: at least 80% valid fHR in each window and at least 3 values.
Intervals: 95% cluster bootstrap over women, 2,000 resamples. Descriptive; same data as the primary analysis.

Usage:
    python3 msp_wang_windows.py --root ~/msp
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np  # noqa: E402
from msp_step4_analysis import SEED, group_mean_ci, win_values  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402

# the published reference (as recorded from the preprint, to be checked against the original): mean fHR 135.13, 140.23,
# 133.40 bpm and SD 5.82, 10.99, 7.35 bpm in the windows before, during and after the event
WANG = {"during": (140.23 - 135.13, 10.99 - 5.82), "post": (133.40 - 135.13, 7.35 - 5.82)}


def make_wstats(mode):
    def wstats(f, vf, a, t0, d, cov_min):
        B, covB, _ = win_values(f, vf, t0 - 10, t0, a)
        if mode == "during":
            R, covR, _ = win_values(f, vf, t0, t0 + d, a)
        else:
            R, covR, _ = win_values(f, vf, t0 + d, t0 + d + 10, a)
        if covB < cov_min or covR < cov_min or len(B) < 3 or len(R) < 3:
            return None
        mB = float(B.mean())
        return {"mean_B": mB, "d_mean": float(R.mean()) - mB, "d_sd": float(R.std(ddof=1)) - float(B.std(ddof=1))}
    return wstats


def with_events(prep, rows_by_w):
    out = {}
    for w, P in prep.items():
        evs = rows_by_w.get(w, [])
        if evs:
            out[w] = dict(P, events=evs)
    return out


def run(prep, mode):
    original = S5.wstats
    try:
        S5.wstats = make_wstats(mode)
        return S5.run_pipeline(prep, {})
    finally:
        S5.wstats = original


def fmt(c):
    return "    (too few)        " if c is None or not np.isfinite(c[0]) else f"{c[0]:+6.2f} [{c[1]:+6.2f},{c[2]:+6.2f}]"


def summarise(rows, rng, boot=2000):
    if len(rows) < 5:
        return None
    w = [r["id"] for r in rows]
    return {"n": len(rows), "women": len(set(w)),
            "ev_mean": group_mean_ci([r["raw_mean"] for r in rows], w, rng, boot),
            "D_mean": group_mean_ci([r["D_mean"] for r in rows], w, rng, boot),
            "ev_sd": group_mean_ci([r["raw_sd"] for r in rows], w, rng, boot),
            "D_sd": group_mean_ci([r["D_sd"] for r in rows], w, rng, boot)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--boot", type=int, default=2000)
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    prep, _ = S5.prepare(a_.root, a_.out)

    # non-isolated respiratory events of the same women, same quality rules as step 3a (except isolation and coverage)
    non_iso = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(a_.out, "step3a_events.csv"))):
        if (r["kind"] == "resp" and r["flagged"] == "0" and r["in_sleep"] == "1" and r["artifact"] == "0"
                and r["hr_lag"] == "0" and r["isolated"] == "0" and r["id"] in prep):
            non_iso[r["id"]].append({"kind": "resp", "type": r["type"], "group": "non-isolated", "drop": "", "stage": r["stage"],
                                     "pos": r["pos"], "start_s": r["start_s"], "dur_s": r["dur_s"]})
    prep_iso = {w: dict(P, events=[e for e in P["events"] if e["kind"] == "resp"]) for w, P in prep.items()}
    prep_non = with_events(prep, non_iso)
    print(f"women with isolated events: {len(prep_iso)}; with non-isolated events: {len(prep_non)}")

    rng = np.random.default_rng(SEED)
    out_rows = []
    for mode, lab in (("during", "DURING minus PRE"), ("post", "POST minus PRE")):
        iso = run(prep_iso, mode)
        non = run(prep_non, mode) if prep_non else []
        sets = [("isolated, all", iso), ("isolated, hypoxic (>= 3 points)", [r for r in iso if r["group"].endswith("/Hyp")]),
                ("isolated, not hypoxic", [r for r in iso if r["group"].endswith("/NoHyp")]),
                ("isolated, with arousal", [r for r in iso if r["group"].startswith("A+")]),
                ("isolated, without arousal", [r for r in iso if r["group"].startswith("A-")]),
                ("NOT isolated (clustered)", non), ("all events (isolated + clustered)", iso + non)]
        print("\n" + "=" * 8 + f" {lab}: change of the fHR mean and of the fHR standard deviation (bpm) " + "=" * 8)
        print(f"  {'event set':36s} {'events':>6s} {'women':>5s} | {'event only: mean':>21s} {'minus controls: mean':>21s} | "
              f"{'event only: SD':>21s} {'minus controls: SD':>21s}")
        for name, rows in sets:
            s = summarise(rows, rng, a_.boot)
            if s is None:
                print(f"  {name:36s}   too few events")
                continue
            print(f"  {name:36s} {s['n']:6d} {s['women']:5d} | {fmt(s['ev_mean'])} {fmt(s['D_mean'])} | {fmt(s['ev_sd'])} {fmt(s['D_sd'])}")
            out_rows.append([mode, name, s["n"], s["women"]] + [f"{s[k][i]:.4f}" for k in ("ev_mean", "D_mean", "ev_sd", "D_sd") for i in range(3)])
        print(f"  reference, Wang et al. 2025 (their windows, event only, as recorded; check the preprint): "
              f"mean {WANG[mode][0]:+.2f}, SD {WANG[mode][1]:+.2f}")
    p = os.path.join(a_.out, "step7b_wang_windows.csv")
    with open(p, "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["window", "event_set", "events", "women"] + [f"{k}_{x}" for k in ("event_mean", "D_mean", "event_sd", "D_sd") for x in ("est", "lo", "hi")])
        w_.writerows(out_rows)
    print(f"\ntable: {p}\nPOST HOC. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
