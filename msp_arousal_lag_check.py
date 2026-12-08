#!/usr/bin/env python3
"""
POST HOC check, annotations only (no fetal heart rate is read): how long after the END of an isolated respiratory event
does the nearest arousal begin?  It shows whether the 15-s attribution window of the plan is reasonable.
(needs msp_inventory.py, msp_step1c.py, msp_step3a_events.py and msp_step2c_axis_check.csv)

Events counted: respiratory events of the 83 analysed women that are in sleep and isolated (no other respiratory event
from 30 s before onset to 60 s after the end), the same rules as step 3a before the artifact and coverage filters.
For every event the FIRST arousal onset (any arousal type) from the event onset to 60 s after its end is taken, and its lag
= arousal onset - event end is binned. The scorer's own tag AROUSAL-RESP (an arousal attributed to a respiratory event) is
shown separately: its lag distribution is an empirical anchor for the attribution window.
Chance reference: the arousal rate of the night gives the share of events that would have an unrelated arousal in a window.

Usage:
    python3 msp_arousal_lag_check.py --root ~/msp
"""
import argparse
import bisect
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step1c import edf_start_tod  # noqa: E402
from msp_step3a_events import AROUS, RESP, SLEEP, arr, load_events, overlaps  # noqa: E402

BINS = [(-1e9, 0, "began during the event (lag < 0)"), (0, 5, "0 to 5 s after the end"), (5, 10, "5 to 10 s"),
        (10, 15, "10 to 15 s"), (15, 20, "15 to 20 s"), (20, 30, "20 to 30 s"), (30, 60, "30 to 60 s")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    axis = list(csv.DictReader(open(os.path.join(a_.out, "step2c_axis_check.csv"))))
    women = [r["id"] for r in axis if r.get("r_scale2", "") != "" and r.get("nsrr_flagged", "0") == "0"]
    d_psg = os.path.join(a_.root, "original", "PSG")
    lags_all, lags_resp, n_ev, n_none = [], [], 0, 0
    arousal_hours = 0.0
    n_arousals = 0
    for w in women:
        sid = "msp-" + w
        p_edf, p_csv = os.path.join(d_psg, sid + ".edf"), os.path.join(d_psg, sid + ".csv")
        if not (os.path.exists(p_edf) and os.path.exists(p_csv)):
            continue
        h = read_edf_header(p_edf)
        st = edf_start_tod(h)
        if st is None:
            continue
        ev = load_events(p_csv, st)
        eps = sorted((s, t) for t in SLEEP for (s, _, _) in ev.get(t, []))
        ep_s = [e[0] for e in eps]
        if not ep_s:
            continue

        def in_sleep(t):
            j = bisect.bisect_right(ep_s, t) - 1
            return j >= 0 and t < ep_s[j] + 31

        arousal_hours += len(ep_s) * 30 / 3600
        rows = sorted((x[0], x[1]) for t in RESP for x in ev.get(t, []))
        RS = np.array([r[0] for r in rows])
        RE = np.array([r[1] for r in rows])
        AS_a, _ = arr(ev, AROUS)
        AS_r, _ = arr(ev, ("AROUSAL-RESP",))
        n_arousals += len(AS_a)
        for k in range(len(RS)):
            s0, e0 = float(RS[k]), float(RE[k])
            if not in_sleep(s0):
                continue
            other = np.delete(np.arange(len(RS)), k)
            if overlaps(RS[other], RE[other], s0 - 30, e0 + 60):
                continue
            n_ev += 1
            c = AS_a[(AS_a >= s0) & (AS_a <= e0 + 60)]
            if len(c):
                lags_all.append(float(c.min() - e0))
            else:
                n_none += 1
            cr = AS_r[(AS_r >= s0) & (AS_r <= e0 + 60)]
            if len(cr):
                lags_resp.append(float(cr.min() - e0))

    lags_all = np.array(lags_all)
    lags_resp = np.array(lags_resp)
    print(f"\n{len(women)} analysed women; isolated respiratory events in sleep: {n_ev}")
    print(f"events with no arousal from onset to 60 s after the end: {n_none} ({100 * n_none / max(n_ev, 1):.0f}%)")
    print("\nFirst arousal onset after the event onset, lag relative to the event end:")
    print(f"  {'bin':36s} {'events':>7s} {'share of events':>16s}")
    for lo, hi, lab in BINS:
        n = int(((lags_all >= lo) & (lags_all < hi)).sum())
        print(f"  {lab:36s} {n:7d} {100 * n / max(n_ev, 1):15.1f}%")
    within15 = int((lags_all < 15).sum())
    print(f"  attributed with the 15-s rule (onset up to 15 s after the end): {within15} ({100 * within15 / max(n_ev, 1):.1f}%)")
    if len(lags_resp):
        print(f"\nScorer-tagged AROUSAL-RESP: {len(lags_resp)} events have one; lag after the event end, percentiles:")
        for q in (50, 75, 90, 95, 99):
            print(f"  {q}th percentile: {np.percentile(lags_resp, q):+.1f} s")
        print(f"  share with lag up to 15 s: {100 * float((lags_resp <= 15).mean()):.1f}%;  up to 10 s: "
              f"{100 * float((lags_resp <= 10).mean()):.1f}%;  up to 20 s: {100 * float((lags_resp <= 20).mean()):.1f}%")
    rate = n_arousals / max(arousal_hours, 1e-9)
    print(f"\nChance reference: {n_arousals} arousals in {arousal_hours:.0f} h of scored sleep = {rate:.1f} per hour;")
    for w_ in (5, 10, 15, 30):
        print(f"  an unrelated arousal falls in a window of {w_:2d} s with probability about {100 * (1 - np.exp(-rate * w_ / 3600)):.1f}%")
    print("\nPOST HOC, annotations only. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
