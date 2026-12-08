#!/usr/bin/env python3
"""
MSP step 6: the four remaining PRE-SPECIFIED sensitivity analyses of the plan, those that change the event list
(needs the patched msp_step5_robustness.py, msp_step3c_hypoxia.py and the other scripts; reads step3a / step3b / step3c / step2c outputs)

  #1  add the NSRR-flagged women whose event-level coverage passes
  #2  relax isolation to [t0 - 15, t0 + d + 30] s (instead of [t0 - 30, t0 + d + 60])
  #4  exclude events whose desaturation could belong to an earlier event (flag from step 3b)
  #6  coverage threshold 70% in both windows (the 90% arm was done in step 5)

Each variant rebuilds the event list from step3a_events.csv with the changed rule, measures SpO2 drop for events that were not in
the baseline list (same rule as step 3c), reruns the whole pipeline (matched controls, outcomes) and refits the primary model.
Output: one table (events, women, arousal and SpO2-drop coefficients for dMean and dSD) plus the variant event lists in
<out>/variants/<name>/.

Usage:
    python3 msp_step6_variants.py --root ~/msp
"""
import argparse
import csv
import os
import shutil
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step2_qc import read_channel  # noqa: E402
from msp_step3c_hypoxia import spo2_metrics  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402

KEYS = ["id", "kind", "group", "type", "start_s", "end_s", "dur_s", "stage", "pos", "ar_resp", "ar_other", "desat",
        "baseline", "nadir", "drop", "burden", "nadir_delay_s", "n_ctrl"]


def relaxed_isolation(resp):
    by_w = defaultdict(list)
    for r in resp:
        by_w[r["id"]].append((float(r["start_s"]), float(r["end_s"])))
    flag = {}
    for r in resp:
        s, e = float(r["start_s"]), float(r["end_s"])
        lo, hi = s - 15, e + 30
        others = [(a, b) for (a, b) in by_w[r["id"]] if not (a == s and b == e) and a <= hi and b >= lo]
        flag[id(r)] = (len(others) == 0)
    return flag


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    d_psg = os.path.join(a_.root, "original", "PSG")
    rows = list(csv.DictReader(open(os.path.join(a_.out, "step3a_events.csv"))))
    resp = [r for r in rows if r["kind"] == "resp"]
    iso_relaxed = relaxed_isolation(resp)

    ambiguous = set()
    p3b = os.path.join(a_.out, "step3b_spo2_events.csv")
    if os.path.exists(p3b):
        for r in csv.DictReader(open(p3b)):
            if r.get("possibly_earlier_event") == "1":
                ambiguous.add((r["id"], r["start_s"]))
    else:
        print("note: step3b_spo2_events.csv not found, variant #4 will be skipped")
    ref, ref_spont = {}, []
    for r in csv.DictReader(open(os.path.join(a_.out, "step3c_final_events.csv"))):
        if r["kind"] == "resp":
            ref[(r["id"], r["start_s"])] = r
        else:
            ref_spont.append({k: r.get(k, "") for k in KEYS})  # arousal-only events stay in every list: they share the random stream of the controls

    def base_ok(r):
        return r["flagged"] == "0" and r["in_sleep"] == "1" and r["isolated"] == "1" and r["artifact"] == "0" \
            and r["hr_lag"] == "0" and r["cov_ok"] == "1"

    def cov(r, thr):
        return float(r["covB"]) >= thr and float(r["covR"]) >= thr

    def common(r):  # everything except the rule that a variant changes
        return r["in_sleep"] == "1" and r["artifact"] == "0" and r["hr_lag"] == "0"

    variants = {
        "baseline": lambda r: base_ok(r),
        "#1 add NSRR-flagged women": lambda r: common(r) and r["isolated"] == "1" and r["cov_ok"] == "1",
        "#2 relaxed isolation (-15/+30)": lambda r: common(r) and r["flagged"] == "0" and iso_relaxed[id(r)] and r["cov_ok"] == "1",
        "#4 exclude ambiguous desaturations": lambda r: base_ok(r) and (r["id"], r["start_s"]) not in ambiguous,
        "#6 coverage 70%": lambda r: common(r) and r["flagged"] == "0" and r["isolated"] == "1" and cov(r, 0.7),
    }
    if not ambiguous:
        variants.pop("#4 exclude ambiguous desaturations")

    chosen = {name: [r for r in resp if fn(r)] for name, fn in variants.items()}
    need = defaultdict(list)
    for name, evs in chosen.items():
        for r in evs:
            if (r["id"], r["start_s"]) not in ref:
                need[r["id"]].append(r)
    new_metrics, lost = {}, 0
    for w, evs in sorted(need.items()):
        p = os.path.join(d_psg, "msp-" + w + ".edf")
        h = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        if "SpO2" not in idx:
            continue
        sp = read_channel(p, h, idx["SpO2"])
        kf = int(round(h["signals"][idx["SpO2"]]["fs"]))
        s1 = sp[: (len(sp) // kf) * kf].reshape(-1, kf).mean(axis=1)
        s1 = np.where((s1 >= 50) & (s1 <= 100.5), s1, np.nan)
        for r in evs:
            m = spo2_metrics(s1, float(r["start_s"]), float(r["end_s"]))
            if m is None:
                lost += 1
            else:
                new_metrics[(r["id"], r["start_s"])] = m
    print(f"SpO2 measured for {len(new_metrics)} events that were not in the baseline list ({lost} without a valid SpO2 window)")

    print(f"\n  {'variant':38s} {'events':>6s} {'women':>5s} | {'dMean arousal':>20s} {'dMean drop/pp':>20s} | {'dSD arousal':>20s} {'dSD drop/pp':>20s}")
    for name, evs in chosen.items():
        out_rows = []
        for r in evs:
            key = (r["id"], r["start_s"])
            if key in ref:
                out_rows.append({k: ref[key].get(k, "") for k in KEYS})
                continue
            m = new_metrics.get(key)
            if m is None:
                continue
            arousal = r.get("ar_resp") == "1" or r.get("ar_other") == "1"
            grp = ("A+" if arousal else "A-") + "/" + ("Hyp" if m["drop"] >= 3.0 else "NoHyp")
            out_rows.append({**{k: r.get(k, "") for k in ("id", "kind", "type", "start_s", "end_s", "dur_s", "stage", "pos", "ar_resp", "ar_other", "desat")},
                             **m, "group": grp, "n_ctrl": ""})
        out_rows += ref_spont
        sub = os.path.join(a_.out, "variants", name.split(" ")[0].replace("#", "v").replace("baseline", "baseline"))
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, "step3c_final_events.csv"), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=KEYS)
            wr.writeheader()
            wr.writerows(out_rows)
        shutil.copy(os.path.join(a_.out, "step2c_axis_check.csv"), os.path.join(sub, "step2c_axis_check.csv"))
        prep, _ = S5.prepare(a_.root, sub)
        res = S5.run_pipeline(prep, {"cov_min": 0.7} if name.startswith("#6") else {})  # #6 must relax the coverage rule in the pipeline too
        fp = S5.fit_primary(res)
        if fp is None:
            print(f"  {name:38s} too few events")
            continue
        print(f"  {name:38s} {fp['n']:6d} {fp['G']:5d} | {S5.fmt(fp['D_mean']['ar']):>20s} {S5.fmt(fp['D_mean']['dr']):>20s} | "
              f"{S5.fmt(fp['D_sd']['ar']):>20s} {S5.fmt(fp['D_sd']['dr']):>20s}", flush=True)
    print("\nBaseline row must equal Step 4 (dMean +0.16 / +0.17; dSD +1.10 / -0.07). Estimates are [95% CI from the model].")
    print("Done. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
