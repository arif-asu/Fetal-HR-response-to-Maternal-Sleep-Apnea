#!/usr/bin/env python3
"""
MSP step 6b: do the quiet-period margins around the matched control windows matter?
(needs the patched msp_step5_robustness.py and the other scripts in the same folder)

A control window starting at t must be 'quiet'. The plan text says: no event, arousal, desaturation onset, position change,
artifact or HR_Lag within [t - 90, t + 60] seconds (90 s BEFORE t, 60 s AFTER t).
While re-reading the code it turned out that it marks, around every event [s0, e0], the interval [s0 - 90, e0 + 60] as
forbidden for t. That protects [t - 60, t + 90]: 60 s before and 90 s after, the reverse of the plan text.

This script reruns the whole pipeline (controls, outcomes, primary model, group means) with three margin settings:
    implemented in all earlier steps : quiet from t-60 to t+90
    plan text, taken literally       : quiet from t-90 to t+60
    strictest (symmetric)            : quiet from t-90 to t+90
and prints the primary coefficients and the group estimates side by side. If they agree, the discrepancy is a documentation
matter (log it as a deviation); if not, the plan text version becomes a sensitivity analysis that has to be reported.

Usage:
    python3 msp_step6b_margin_check.py --root ~/msp
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step1c import edf_start_tod  # noqa: E402
from msp_step2_qc import read_channel  # noqa: E402
from msp_step3a_events import load_events  # noqa: E402
from msp_step4_analysis import AROUS, GROUPS, POSITIONS, RESP, SLEEP  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402


def prepare_margins(root, out_dir, before, after):
    """Same as msp_step5_robustness.prepare, but the quiet zone is [t - before, t + after]:
    an event [s0, e0] forbids every t in [s0 - after, e0 + before]."""
    d_psg = os.path.join(root, "original", "PSG")
    rows = [r for r in csv.DictReader(open(os.path.join(out_dir, "step3c_final_events.csv"))) if r["group"] in GROUPS]
    axis = {}
    p_axis = os.path.join(out_dir, "step2c_axis_check.csv")
    if os.path.exists(p_axis):
        for r in csv.DictReader(open(p_axis)):
            try:
                axis[r["id"]] = (int(r["a_scale2"]), float(r["r_scale2"]))
            except (ValueError, KeyError):
                pass
    good = sorted(a for a, r in axis.values() if r >= 0.5)
    a_def = int(round(good[len(good) // 2])) if good else 2
    by_w = defaultdict(list)
    for r in rows:
        by_w[r["id"]].append(r)
    prep = {}
    for w, evs in sorted(by_w.items()):
        sid = "msp-" + w
        hd = read_edf_header(os.path.join(d_psg, sid + ".edf"))
        idx = {s["label"]: i for i, s in enumerate(hd["signals"])}
        a, r_ = axis.get(w, (a_def, 0.0))
        if r_ < 0.5:
            a = a_def
        f = read_channel(os.path.join(d_psg, sid + ".edf"), hd, idx["FHR2"])
        ev = load_events(os.path.join(d_psg, sid + ".csv"), edf_start_tod(hd))
        dur_s = hd["duration_h"] * 3600
        eps = sorted((s, t) for t in SLEEP for (s, _, _) in ev.get(t, []))
        pos = sorted((s, t) for t in POSITIONS for (s, _, _) in ev.get(t, []))
        bad = np.zeros(int(dur_s) + 400, bool)

        def mark(lo, hi, bad=bad):
            bad[max(int(lo), 0):max(int(hi), 0) + 1] = True

        for t in RESP + AROUS:
            for (s0, e0, _) in ev.get(t, []):
                mark(s0 - after, e0 + before)
        for (s0, e0, loc) in ev.get("SIGNAL-ARTIFACT", []):
            if loc.startswith(("SpO2", "Resp.")):
                mark(s0 - after, e0 + before)
        for t in ("HR_Lag", "HR_Resampled_Lag"):
            for (s0, e0, _) in ev.get(t, []):
                mark(s0 - after, e0 + before)
        for (s0, _, _) in ev.get("DESAT", []):
            mark(s0 - after, s0 + before)
        for s0, _ in pos:
            mark(s0 - after, s0 + before)
        prep[w] = {"f": f, "a": a, "dur_s": dur_s, "ep_s": [e[0] for e in eps], "ep_t": [e[1] for e in eps],
                   "pos_s": [x[0] for x in pos], "pos_t": [x[1] for x in pos], "bad": bad, "events": evs,
                   "arousals": sorted((s, e) for t in AROUS for (s, e, _) in ev.get(t, []))}
    return prep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    settings = [("implemented so far: quiet t-60..t+90", 60, 90), ("plan text literally: quiet t-90..t+60", 90, 60),
                ("symmetric: quiet t-90..t+90", 90, 90)]
    print(f"{'margin setting':42s} {'events':>6s} {'women':>5s} | {'dMean arousal':>20s} {'dMean drop/pp':>20s} | {'dSD arousal':>20s} {'dSD drop/pp':>20s}")
    runs = []
    for name, before, after in settings:
        prep = prepare_margins(a_.root, a_.out, before, after)
        res = S5.run_pipeline(prep, {})
        fp = S5.fit_primary(res)
        runs.append((name, res))
        print(f"{name:42s} {fp['n']:6d} {fp['G']:5d} | {S5.fmt(fp['D_mean']['ar']):>20s} {S5.fmt(fp['D_mean']['dr']):>20s} | "
              f"{S5.fmt(fp['D_sd']['ar']):>20s} {S5.fmt(fp['D_sd']['dr']):>20s}", flush=True)
    print("\nGroup estimates (event-weighted means, chance-controlled), dSD then dMean")
    print(f"  {'margin setting':42s} " + " ".join(f"{g:>12s}" for g in GROUPS))
    for key, lab in ((1, "dSD"), (0, "dMean")):
        for name, res in runs:
            gm = S5.group_means(res)
            print(f"  {lab:5s} {name[:36]:36s} " + " ".join(f"{gm[g][key]:+12.2f}" for g in GROUPS))
    print("\nThe first row must equal Step 4 (dMean +0.16 / +0.17; dSD +1.10 / -0.07). Done. Copy the output and send it to me.")


if __name__ == "__main__":
    main()
