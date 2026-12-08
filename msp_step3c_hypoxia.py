#!/usr/bin/env python3
"""
MSP step 3c: define hypoxia from the MEASURED SpO2 curve, not from the DESAT annotation
(needs msp_inventory.py, msp_step1c.py, msp_step2_qc.py, msp_step3a_events.py; reads <out>/step3a_events.csv)

Why: step 3b showed that the DESAT annotation is a weak hypoxia flag. Among events that have both an arousal and a DESAT
annotation the measured SpO2 drop had a median of only 2.0% (69% below 3%), while events without arousal had 3.0%
(82% >= 3%). So the flag mixes shallow and real desaturations.

New exposure definition (fixed here, BEFORE any fetal outcome is looked at):
    baseline = highest 1-s SpO2 in the 20 s before event onset (needs >= 10 valid seconds)
    window   = [event start, event end + 45 s]  (needs >= 70% valid seconds)
    drop     = baseline - lowest SpO2 in the window;   hypoxic = drop >= 3 %      (same 3% as the AASM hypopnea rule)
    burden   = sum over the window of max(baseline - SpO2, 0)   (%.s)
Events are then grouped by  arousal (A+/A-)  x  measured hypoxia (Hyp / NoHyp).
Spontaneous arousals get the same SpO2 measure (window = [start, start + 45 s]) so we can see how many of them are
accompanied by a desaturation.

Output: funnel table and <out>/step3c_final_events.csv  (the analysis list: all eligible events with covariates).

Usage:
    python3 msp_step3c_hypoxia.py --root ~/msp
"""
import argparse
import csv
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step2_qc import read_channel  # noqa: E402

DROP_MIN = 3.0
BASE_S = 20
WIN_AFTER = 45


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8)


def spo2_metrics(s1, start, end):
    i0 = int(start)
    j1 = int(end + WIN_AFTER) + 1
    if i0 - BASE_S < 0 or j1 >= len(s1):
        return None
    b = s1[i0 - BASE_S:i0 + 1]
    if np.isfinite(b).sum() < 10:
        return None
    w = s1[i0:j1]
    if np.isfinite(w).mean() < 0.7:
        return None
    base = float(np.nanmax(b))
    nadir = float(np.nanmin(w))
    return {"baseline": round(base, 1), "nadir": round(nadir, 1), "drop": round(base - nadir, 1),
            "burden": round(float(np.nansum(np.maximum(base - w, 0))), 1),
            "nadir_delay_s": int(np.nanargmin(w) - (end - start))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    d = os.path.join(a.root, "original", "PSG")
    rows = list(csv.DictReader(open(os.path.join(a.out, "step3a_events.csv"))))
    keep = [r for r in rows if r["flagged"] == "0" and r["in_sleep"] == "1" and r["isolated"] == "1"
            and r["artifact"] == "0" and r["hr_lag"] == "0" and r["cov_ok"] == "1"]
    resp = [r for r in keep if r["kind"] == "resp"]
    spont = [r for r in keep if r["kind"] == "arousal"]
    print(f"eligible after step 3a filters: {len(resp)} respiratory events, {len(spont)} spontaneous arousals")

    by_w = defaultdict(list)
    for r in keep:
        by_w[r["id"]].append(r)
    out_rows, lost = [], Counter()
    for k, (w, evs) in enumerate(sorted(by_w.items()), 1):
        p = os.path.join(d, "msp-" + w + ".edf")
        h = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        if "SpO2" not in idx:
            lost["no SpO2 channel"] += len(evs)
            continue
        sp = read_channel(p, h, idx["SpO2"])
        kf = int(round(h["signals"][idx["SpO2"]]["fs"]))
        s1 = sp[: (len(sp) // kf) * kf].reshape(-1, kf).mean(axis=1)
        s1 = np.where((s1 >= 50) & (s1 <= 100.5), s1, np.nan)
        for r in evs:
            m = spo2_metrics(s1, float(r["start_s"]), float(r["end_s"]))
            if m is None:
                lost["SpO2 baseline/window not valid"] += 1
                continue
            arousal = (r.get("ar_resp") == "1") or (r.get("ar_other") == "1")
            if r["kind"] == "resp":
                grp = ("A+" if arousal else "A-") + "/" + ("Hyp" if m["drop"] >= DROP_MIN else "NoHyp")
            else:
                grp = "spont/" + ("Hyp" if m["drop"] >= DROP_MIN else "NoHyp")
            out_rows.append({**{k2: r.get(k2, "") for k2 in ("id", "kind", "type", "start_s", "end_s", "dur_s", "stage",
                                                              "pos", "ar_resp", "ar_other", "desat", "n_ctrl")},
                             **m, "group": grp})
        if k % 20 == 0:
            print(f"  ... {k}/{len(by_w)} women")

    section("1. Events lost because SpO2 could not be measured")
    print("  " + (str(dict(lost)) if lost else "none"))

    section("2. Respiratory events: arousal x measured hypoxia (final analysis cohort)")
    R = [r for r in out_rows if r["kind"] == "resp"]
    print(f"  {len(R)} events, {len({r['id'] for r in R})} women with a measured SpO2 window")
    print(f"  {'group':12s} {'events':>7s} {'women':>6s} {'women>=3':>9s} {'med drop %':>11s} {'med burden':>11s} "
          f"{'REM %':>6s} {'supine %':>9s} {'med n_ctrl':>11s}")
    for g in ("A+/Hyp", "A+/NoHyp", "A-/Hyp", "A-/NoHyp"):
        rr = [r for r in R if r["group"] == g]
        if not rr:
            print(f"  {g:12s} {0:7d}")
            continue
        wc = Counter(r["id"] for r in rr)
        nc = [float(r["n_ctrl"]) for r in rr if r["n_ctrl"] != ""]
        print(f"  {g:12s} {len(rr):7d} {len(wc):6d} {sum(v >= 3 for v in wc.values()):9d} "
              f"{statistics.median(r['drop'] for r in rr):11.1f} {statistics.median(r['burden'] for r in rr):11.1f} "
              f"{100 * sum(r['stage'] == 'SLEEP-REM' for r in rr) / len(rr):6.0f} "
              f"{100 * sum(r['pos'] == 'POSITION-SUPINE' for r in rr) / len(rr):9.0f} "
              f"{(statistics.median(nc) if nc else float('nan')):11.0f}")
    print("  (a group with fewer than ~100 events or ~30 women with >= 3 events is exploratory only)")

    section("3. Does the SpO2 drop vary enough inside the hypoxic cells? (needed for dose-response)")
    for g in ("A+/Hyp", "A-/Hyp"):
        v = [r["drop"] for r in R if r["group"] == g]
        if v:
            q = np.percentile(v, [10, 25, 50, 75, 90])
            print(f"  {g}: drop p10/25/50/75/90 = " + " / ".join(f"{x:.1f}" for x in q) + " %")
    print(f"  type mix of all final respiratory events: {dict(Counter(r['type'] for r in R))}")

    section("4. Spontaneous arousals: how many come with a desaturation?")
    S = [r for r in out_rows if r["kind"] == "arousal"]
    nh = sum(r["group"] == "spont/Hyp" for r in S)
    print(f"  {len(S)} events, {len({r['id'] for r in S})} women; with measured drop >= 3%: {nh} ({100 * nh / max(len(S), 1):.0f}%)")
    print(f"  clean 'arousal-only' group (no desaturation): {len(S) - nh} events, "
          f"{len({r['id'] for r in S if r['group'] == 'spont/NoHyp'})} women")
    print(f"  stage mix: {dict(Counter(r['stage'] for r in S if r['group'] == 'spont/NoHyp'))}")

    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, "step3c_final_events.csv")
    keys = ["id", "kind", "group", "type", "start_s", "end_s", "dur_s", "stage", "pos", "ar_resp", "ar_other", "desat",
            "baseline", "nadir", "drop", "burden", "nadir_delay_s", "n_ctrl"]
    with open(fp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(out_rows)
    print(f"\nAnalysis list: {fp} ({len(out_rows)} rows)\nDone. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
