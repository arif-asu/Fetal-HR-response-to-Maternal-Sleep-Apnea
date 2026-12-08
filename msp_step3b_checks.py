#!/usr/bin/env python3
"""
MSP step 3b: three checks before any fetal outcome is looked at
(needs msp_inventory.py, msp_step1c.py, msp_step2_qc.py, msp_step3a_events.py; reads <out>/step3a_events.csv)

  A. POSITIVE CONTROL on the corrected time axis: the MATERNAL heart rate must rise after an arousal.
     Event-locked mean change in mHR (bpm, relative to -20..-6 s) around
        - isolated spontaneous arousals (aligned on the arousal onset)
        - hypoxia + arousal events H+A+ (aligned on the AROUSAL onset, not on the event onset)
        - hypoxia without arousal H+A- (aligned on the event onset)
     Expected: flat before 0 s, a clear rise after 0 s (typically peaking within about 4-15 s). A rise BEFORE 0 s,
     or no rise at all, means the time mapping is wrong -> stop and fix before touching fHR.
     (This is mHR, not the study outcome, so looking at it does not compromise the plan.)
  B. SpO2 metrics for every final respiratory event that has a desaturation: baseline, nadir, drop, burden
     (area below baseline) and duration, plus a flag when the desaturation could belong to an earlier event.
  C. Interpolation question: lengths of runs of MISSING fetal samples inside the monitored span. If the authors
     interpolated every gap shorter than 16 s there should be (almost) no missing runs shorter than 8 samples.

Usage:
    python3 msp_step3b_checks.py --root ~/msp
"""
import argparse
import csv
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step1c import edf_start_tod  # noqa: E402
from msp_step2_qc import read_channel, valid  # noqa: E402
from msp_step3a_events import load_events  # noqa: E402

LAGS = np.arange(-20, 42, 2) if np is not None else None
BASE = (-20, -6)


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8)


def read_final(path):
    rows = list(csv.DictReader(open(path)))
    out = {"spont": [], "H+A+": [], "H+A-": [], "H-": []}
    for r in rows:
        if r["flagged"] != "0" or r["in_sleep"] != "1" or r["isolated"] != "1" or r["artifact"] != "0" \
                or r["hr_lag"] != "0" or r["cov_ok"] != "1":
            continue
        if r["kind"] == "arousal":
            out["spont"].append(r)
        elif r["cls"] in ("H+A+", "H+A-"):
            out[r["cls"]].append(r)
        else:
            out["H-"].append(r)
    return out


def zero_runs(valid_mask, first, last):
    inv = ~valid_mask[first:last + 1]
    pad = np.r_[False, inv, False].astype(int)
    dd = np.diff(pad)
    st, en = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
    return list(en - st)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--axis-csv", default=None)
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    d = os.path.join(a_.root, "original", "PSG")
    final = read_final(os.path.join(a_.out, "step3a_events.csv"))
    print({k: len(v) for k, v in final.items()}, "final events per group (from step3a_events.csv)")

    axis_csv = a_.axis_csv or os.path.join(a_.out, "step2c_axis_check.csv")
    axis = {}
    if os.path.exists(axis_csv):
        for r in csv.DictReader(open(axis_csv)):
            try:
                axis[r["id"]] = (int(r["a_scale2"]), float(r["r_scale2"]))
            except (ValueError, KeyError):
                pass
    good = [a for a, r in axis.values() if r >= 0.5]
    a_def = int(round(statistics.median(good))) if good else 2

    women = sorted({r["id"] for g in final.values() for r in g})
    curves = {g: defaultdict(list) for g in final}
    spo2_rows = []
    zr_f, zr_m = [], []
    for k, w in enumerate(women, 1):
        sid = "msp-" + w
        p = os.path.join(d, sid + ".edf")
        h = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        a, r = axis.get(w, (a_def, 0.0))
        if r < 0.5:
            a = a_def
        m = read_channel(p, h, idx["MHR2"])
        vm = valid(m)
        # --- A: mHR event-locked curves (H+A+ is aligned on the AROUSAL onset, the others on the event onset)
        ev_w = None
        for g, rows in final.items():
            for e in (x for x in rows if x["id"] == w):
                s0 = float(e["start_s"])
                if g == "H+A+":
                    if ev_w is None:
                        ev_w = load_events(os.path.join(d, sid + ".csv"), edf_start_tod(h))
                    ons = [x[0] for t in ("AROUSAL-RESP", "AROUSAL", "AROUSAL-LM") for x in ev_w.get(t, [])
                           if s0 <= x[0] <= float(e["end_s"]) + 15]
                    if not ons:
                        continue
                    s0 = min(ons)
                ii = np.rint((s0 - a) / 2.0 + LAGS / 2.0).astype(int)
                if ii.min() < 0 or ii.max() >= len(m):
                    continue
                v = vm[ii]
                if v.mean() < 0.8:
                    continue
                y = np.where(v, m[ii], np.nan)
                b = np.nanmean(y[(LAGS >= BASE[0]) & (LAGS <= BASE[1])])
                if b == b:
                    curves[g][w].append(y - b)
        # --- B: SpO2 metrics
        resp = [x for x in final["H+A+"] + final["H+A-"] if x["id"] == w]
        if resp and "SpO2" in idx:
            st = edf_start_tod(h)
            ev = load_events(os.path.join(d, sid + ".csv"), st)
            des = [x for x in ev.get("DESAT", []) if x[2].startswith("SpO2")]
            allresp = sorted((x[0], x[1]) for t in ("HYPOPNEA", "HYPOPNEA-CENTRAL", "APNEA-OBSTRUCTIVE",
                                                    "APNEA-CENTRAL", "APNEA-MIXED") for x in ev.get(t, []))
            sp = read_channel(p, h, idx["SpO2"])
            kf = int(round(h["signals"][idx["SpO2"]]["fs"]))
            s1 = sp[: (len(sp) // kf) * kf].reshape(-1, kf).mean(axis=1)
            s1 = np.where((s1 >= 50) & (s1 <= 100.5), s1, np.nan)
            for e in resp:
                s0, e0 = float(e["start_s"]), float(e["end_s"])
                cand = [x for x in des if s0 <= x[0] <= e0 + 45]
                if not cand:
                    continue
                ds, de = min(cand)[0], min(cand)[1]
                i0, i1 = int(ds), int(de) + 1
                if i0 < 25 or i1 + 12 >= len(s1):
                    continue
                base = np.nanmax(s1[i0 - 20:i0 + 1]) if np.isfinite(s1[i0 - 20:i0 + 1]).any() else np.nan
                seg = s1[i0:i1 + 10]
                if not (base == base) or not np.isfinite(seg).any():
                    continue
                nadir = float(np.nanmin(seg))
                burden = float(np.nansum(np.maximum(base - s1[i0:i1], 0)))
                prev_end = max([x[1] for x in allresp if x[1] < s0 - 1e-6] or [-1e9])
                spo2_rows.append({"id": w, "cls": e["cls"], "start_s": e["start_s"], "baseline": round(float(base), 1),
                                  "nadir": round(nadir, 1), "drop": round(float(base) - nadir, 1),
                                  "burden": round(burden, 1), "desat_dur_s": round(de - ds, 1),
                                  "possibly_earlier_event": int(ds <= prev_end + 45)})
        if k % 20 == 0:
            print(f"  ... {k}/{len(women)} women")

    # ---------------------------------------------------------------------- A
    section("A. Positive control: change in MATERNAL HR (bpm) around event onset (mean over women of women means)")
    gnames = ["spont", "H+A+", "H+A-"]
    summ = {}
    for g in gnames:
        wm = [np.nanmean(np.array(c), axis=0) for c in curves[g].values() if len(c) >= 2]
        summ[g] = (np.array(wm) if wm else np.zeros((0, len(LAGS))))
    print("  women with >=2 usable events: " + ", ".join(f"{g}: {len(summ[g])}" for g in gnames))
    print(f"  {'lag (s)':>8s} " + " ".join(f"{g:>16s}" for g in gnames))
    for j, L in enumerate(LAGS):
        cells = []
        for g in gnames:
            x = summ[g][:, j] if len(summ[g]) else np.array([np.nan])
            cells.append(f"{np.nanmean(x):+6.2f} ({np.nanstd(x) / max(np.sqrt(len(x)), 1):4.2f})")
        print(f"  {L:8d} " + " ".join(f"{c:>16s}" for c in cells))
    print("  values are mean change (SE across women). Baseline = mean of -20..-6 s.")
    for g in gnames:
        if len(summ[g]):
            mean = np.nanmean(summ[g], axis=0)
            pre = float(np.nanmean(mean[(LAGS >= -10) & (LAGS <= 0)]))
            pk = int(np.nanargmax(mean))
            print(f"  {g:6s}: mean change -10..0 s = {pre:+.2f} bpm; peak {mean[pk]:+.2f} bpm at {LAGS[pk]} s")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for g in gnames:
            if len(summ[g]):
                mu = np.nanmean(summ[g], axis=0)
                se = np.nanstd(summ[g], axis=0) / np.sqrt(len(summ[g]))
                ax.plot(LAGS, mu, label=f"{g} (n={len(summ[g])} women)")
                ax.fill_between(LAGS, mu - se, mu + se, alpha=0.2)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("time from event onset (s)")
        ax.set_ylabel("change in maternal HR (bpm)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fp = os.path.join(a_.out, "step3b_mhr_positive_control.png")
        fig.savefig(fp, dpi=150)
        print(f"  figure saved: {fp}")
    except Exception as e:  # noqa: BLE001
        print(f"  (no figure: {e})")

    # ---------------------------------------------------------------------- B
    section("B. SpO2 metrics of final hypoxic events (class H+A+ and H+A-)")
    if spo2_rows:
        for c in ("H+A+", "H+A-"):
            rr = [r for r in spo2_rows if r["cls"] == c]
            if not rr:
                continue
            q = lambda k: np.percentile([r[k] for r in rr], [10, 50, 90])  # noqa: E731
            dq, nq, bq, tq = q("drop"), q("nadir"), q("burden"), q("desat_dur_s")
            print(f"  {c}: n={len(rr)} events, {len({r['id'] for r in rr})} women; "
                  f"drop p10/50/90 {dq[0]:.1f}/{dq[1]:.1f}/{dq[2]:.1f} %, nadir {nq[0]:.0f}/{nq[1]:.0f}/{nq[2]:.0f} %, "
                  f"burden {bq[0]:.0f}/{bq[1]:.0f}/{bq[2]:.0f} %.s, duration {tq[0]:.0f}/{tq[1]:.0f}/{tq[2]:.0f} s; "
                  f"drop >= 3%: {100 * np.mean([r['drop'] >= 3 for r in rr]):.0f}%")
        amb = sum(r["possibly_earlier_event"] for r in spo2_rows)
        print(f"  desaturations that could belong to an earlier respiratory event (onset within 45 s of its end): "
              f"{amb} of {len(spo2_rows)} ({100 * amb / len(spo2_rows):.0f}%)")
        fp = os.path.join(a_.out, "step3b_spo2_events.csv")
        with open(fp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(spo2_rows[0].keys()))
            wr.writeheader()
            wr.writerows(spo2_rows)
        print(f"  per-event table: {fp}")
    else:
        print("  no SpO2 metrics could be computed")

    # ---------------------------------------------------------------------- C
    section("C. Runs of MISSING fetal samples inside the monitored span (all women with HR channels)")
    for sid in sorted(f[:-4] for f in os.listdir(d) if f.endswith(".edf")):
        p = os.path.join(d, sid + ".edf")
        h = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        if "FHR2" not in idx or "MHR2" not in idx:
            continue
        vm, vf = valid(read_channel(p, h, idx["MHR2"])), valid(read_channel(p, h, idx["FHR2"]))
        mi = np.flatnonzero(vm)
        if len(mi) < 2000:
            continue
        zr_f += zero_runs(vf, int(mi[0]), int(mi[-1]))
        zr_m += zero_runs(vm, int(mi[0]), int(mi[-1]))
    for lab, zr in (("fetal   ", zr_f), ("maternal", zr_m)):
        c = Counter(min(int(x), 12) for x in zr)
        short = sum(v for k2, v in c.items() if k2 < 8)
        print(f"  {lab}: {len(zr)} missing runs; length (samples, 1 sample = 2 s) 1..12+: "
              + ", ".join(f"{k2}:{c.get(k2, 0)}" for k2 in range(1, 13)))
        print(f"            runs shorter than 8 samples (16 s): {short} ({100 * short / max(len(zr), 1):.0f}%)")
    print("  few short runs  -> short gaps were interpolated (so some 'valid' samples are not real measurements)")
    print("  many short runs -> short gaps were left as zeros (so 'valid' = measured)")
    print("\nDone. Copy the terminal output and send it to me; the PNG and CSV stay on your machine.")


if __name__ == "__main__":
    main()
