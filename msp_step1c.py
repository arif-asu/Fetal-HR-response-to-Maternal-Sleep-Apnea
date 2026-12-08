#!/usr/bin/env python3
"""
MSP step 1c  (keep with msp_inventory.py; run after step 1b)

What step 1b showed: every woman has TWO EDFs
    original/PSG/msp-Sxxx.edf        + msp-Sxxx.csv    (raw labels, FHR2 / MHR2, event list as CSV)
    polysomnography/msp-Sxxx.edf     + msp-Sxxx.annot  (NSRR labels, fetal_HR / HR)
This script answers:
  1. FULL list of event types in the original CSVs (step 1b only showed the top 30), with durations,
     and the 'location' values of the key event types.
  2. TIME BASE: are CSV event times consistent with the EDF start time and length?
  3. What does the .annot format look like (first lines + class counts)?
  4. Are FHR2 (original) and fetal_HR (NSRR) the same signal? Same for MHR2 and HR?
     How are gaps coded, and is the 1 Hz fetal series a 2-second 'staircase'?

Usage:
    python3 msp_step1c.py --root ~/msp --n 8

Privacy: only per-woman annotation files are printed (event names, times). No demographic rows.
"""
import argparse
import csv
import datetime as dt
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_channel, read_edf_header  # noqa: E402

KEY_TYPES = ("HYPOPNEA", "APNEA", "AROUSAL", "DESAT", "HR_Lag", "RESP", "POSITION", "SIGNAL-ARTIFACT",
             "DEVICE", "LIGHTS", "SLEEP")


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8)


def tod_seconds(s):
    """'01/01/01 20:38:18.811' -> seconds since midnight (float), or None."""
    try:
        t = s.strip().split(" ")[-1]
        hh, mm, ss = t.split(":")
        return int(hh) * 3600 + int(mm) * 60 + float(ss)
    except Exception:  # noqa: BLE001
        return None


def edf_start_tod(h):
    try:
        hh, mm, ss = (int(x) for x in h["start_time"].split("."))
        return hh * 3600 + mm * 60 + ss
    except Exception:  # noqa: BLE001
        return None


def subjects(root):
    a = os.path.join(root, "original", "PSG")
    b = os.path.join(root, "polysomnography")
    ids = sorted(f[:-4] for f in os.listdir(a) if f.endswith(".edf")) if os.path.isdir(a) else []
    return ids, a, b


def read_orig_csv(path):
    rows = []
    with open(path, newline="", errors="replace") as f:
        for r in csv.DictReader(f):
            s0, s1 = tod_seconds(r.get("newStart", "")), tod_seconds(r.get("newStop", ""))
            rows.append({"type": (r.get("type") or "").strip(), "loc": (r.get("location") or "").strip(),
                         "t0": s0, "t1": s1, "date": (r.get("newStart") or "").split(" ")[0]})
    return rows


# ------------------------------------------------------------------------------------------------ 1
def events_section(ids, a_dir):
    section("1. Event types in original/PSG/*.csv (ALL types)")
    cnt, files, durs, locs = Counter(), defaultdict(set), defaultdict(list), defaultdict(Counter)
    for sid in ids:
        p = os.path.join(a_dir, sid + ".csv")
        if not os.path.exists(p):
            continue
        for r in read_orig_csv(p):
            cnt[r["type"]] += 1
            files[r["type"]].add(sid)
            locs[r["type"]][r["loc"]] += 1
            if r["t0"] is not None and r["t1"] is not None:
                durs[r["type"]].append((r["t1"] - r["t0"]) % 86400)
    print(f"{'type':28s} {'n_events':>9s} {'n_women':>8s} {'median_s':>9s} {'p90_s':>8s}")
    for t, n in cnt.most_common():
        d = sorted(durs[t])
        med = f"{statistics.median(d):.1f}" if d else ""
        p90 = f"{d[int(0.9 * (len(d) - 1))]:.1f}" if d else ""
        print(f"{t[:28]:28s} {n:9d} {len(files[t]):8d} {med:>9s} {p90:>8s}")
    print("\n'location' values of the key types (top 6 each):")
    for t in cnt:
        if any(t.startswith(k) for k in KEY_TYPES) and not t.startswith("SLEEP"):
            print(f"  {t:22s} {dict(locs[t].most_common(6))}")


# ------------------------------------------------------------------------------------------------ 2
def timebase_section(ids, a_dir, n):
    section("2. Time base: CSV event times vs EDF start/length (original/PSG)")
    print("rel = seconds from EDF start, computed as (clock time - EDF start time) mod 24 h")
    print(f"{'subject':9s} {'EDF start':>9s} {'EDF h':>6s} {'lights-off rel s':>16s} {'first sleep rel s':>17s} "
          f"{'last event rel h':>16s} {'n events beyond EDF':>20s} {'distinct dates':>14s}")
    step = max(1, len(ids) // n)
    for sid in ids[::step][:n]:
        pe, pc = os.path.join(a_dir, sid + ".edf"), os.path.join(a_dir, sid + ".csv")
        if not os.path.exists(pc):
            continue
        h = read_edf_header(pe)
        st = edf_start_tod(h)
        rows = read_orig_csv(pc)
        rel = lambda x: (x - st) % 86400 if (x is not None and st is not None) else None  # noqa: E731
        lo = [rel(r["t0"]) for r in rows if r["type"] == "LIGHTS-OFF"]
        sl = [rel(r["t0"]) for r in rows if r["type"].startswith("SLEEP-") and r["type"] != "SLEEP-S0"]
        allrel = [rel(r["t0"]) for r in rows if rel(r["t0"]) is not None]
        beyond = sum(1 for x in allrel if x > h["duration_h"] * 3600 + 60)
        stxt = f"{int(st // 3600):02d}:{int(st % 3600 // 60):02d}" if st is not None else "?"
        print(f"{sid:9s} {stxt:>9s} {h['duration_h']:6.2f} {(f'{min(lo):.0f}' if lo else '-'):>16s} "
              f"{(f'{min(sl):.0f}' if sl else '-'):>17s} {(max(allrel) / 3600 if allrel else float('nan')):16.2f} "
              f"{beyond:20d} {len({r['date'] for r in rows}):14d}")
    print("OK pattern: lights-off near 0-3600 s, first sleep after it, last event <= EDF hours, 0 beyond.")
    print("'distinct dates' = 2 means the CSV date rolls over at midnight (good).")


# ------------------------------------------------------------------------------------------------ 3
def annot_section(root, ids):
    section("3. .annot files (polysomnography/*.annot)")
    d = os.path.join(root, "polysomnography")
    p0 = os.path.join(d, ids[0] + ".annot") if ids else None
    if not p0 or not os.path.exists(p0):
        print("no .annot found")
        return
    print(f"first 14 lines of {os.path.relpath(p0, root)}:")
    with open(p0, errors="replace") as f:
        for i, line in enumerate(f):
            if i >= 14:
                break
            print("   ", repr(line.rstrip("\n"))[:160])
    cls, files = Counter(), defaultdict(set)
    for sid in ids:
        p = os.path.join(d, sid + ".annot")
        if not os.path.exists(p):
            continue
        with open(p, errors="replace") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    cls[parts[0]] += 1
                    files[parts[0]].add(sid)
    if cls:
        print("\nclass (1st tab-separated column) counts over all women:")
        for c, n in cls.most_common(60):
            print(f"   {c[:40]:40s} {n:8d} events / {len(files[c])} women")
    else:
        print("\n(not tab-separated: paste me the lines above and I will write the reader)")


# ------------------------------------------------------------------------------------------------ 4
def stats(x, lo, hi):
    ok = np.isfinite(x)
    xv = x[ok]
    if not len(xv):
        return "empty"
    vals, cnts = np.unique(np.round(xv, 1), return_counts=True)
    top = np.argsort(-cnts)[:3]
    pair = ok[:-1] & ok[1:] & (x[:-1] > 0) & (x[1:] > 0)
    consec = float(np.mean(x[:-1][pair] == x[1:][pair])) if pair.any() else float("nan")
    nz = xv[xv > 0]
    return (f"n={len(x)} nan={100 * (1 - ok.mean()):.1f}% zero={100 * np.mean(xv == 0):.1f}% "
            f"in[{lo},{hi}]={100 * np.mean((xv >= lo) & (xv <= hi)):.1f}% median>0={np.median(nz) if len(nz) else float('nan'):.1f} "
            f"consec_equal={consec:.2f} top={'; '.join(f'{vals[t]:g}({100 * cnts[t] / len(xv):.0f}%)' for t in top)}")


def best_lag(a, b, maxlag=900):
    best = (None, 1e9, 0.0)
    for lag in range(-maxlag, maxlag + 1, 1):
        if lag >= 0:
            x, y = a[lag:], b
        else:
            x, y = a, b[-lag:]
        m = min(len(x), len(y))
        if m < 600:
            continue
        x, y = x[:m], y[:m]
        v = (x > 0) & (y > 0)
        if v.sum() < 300:
            continue
        mad = float(np.mean(np.abs(x[v] - y[v])))
        if mad < best[1]:
            best = (lag, mad, float(np.mean(np.abs(x[v] - y[v]) < 1e-6)))
    return best


def hr_section(ids, a_dir, b_dir, n):
    section("4. Fetal / maternal HR: FHR2 & MHR2 (original) vs fetal_HR & HR (NSRR)")
    if np is None:
        print("numpy missing")
        return
    pairs = (("FHR2", "fetal_HR", 100, 180), ("MHR2", "HR", 50, 130))
    cand = []
    for sid in ids:
        pa, pb = os.path.join(a_dir, sid + ".edf"), os.path.join(b_dir, sid + ".edf")
        if os.path.exists(pb):
            ha = read_edf_header(pa)
            if any(s["label"] == "FHR2" for s in ha["signals"]):
                cand.append(sid)
    print(f"women with FHR2 in original EDF: {len(cand)}")
    step = max(1, len(cand) // n)
    for sid in cand[::step][:n]:
        pa, pb = os.path.join(a_dir, sid + ".edf"), os.path.join(b_dir, sid + ".edf")
        ha, hb = read_edf_header(pa), read_edf_header(pb)
        sa, sb = edf_start_tod(ha), edf_start_tod(hb)
        off = ((sb - sa + 43200) % 86400 - 43200) if (sa is not None and sb is not None) else None
        print(f"\n--- {sid}: original {ha['duration_h']:.2f} h, NSRR {hb['duration_h']:.2f} h, "
              f"header start offset (NSRR - original) = {off} s")
        for la, lb, lo, hi in pairs:
            ia = {s["label"]: i for i, s in enumerate(ha["signals"])}.get(la)
            ib = {s["label"]: i for i, s in enumerate(hb["signals"])}.get(lb)
            if ia is None or ib is None:
                print(f"   {la}/{lb}: channel missing")
                continue
            xa, xb = read_channel(pa, ha, ia), read_channel(pb, hb, ib)
            print(f"   {la:9s}: {stats(xa, lo, hi)}")
            print(f"   {lb:9s}: {stats(xb, lo, hi)}")
            lag, mad, ident = best_lag(xa, xb)
            print(f"   best alignment lag (original index = NSRR index + lag) = {lag} s, "
                  f"mean |diff| = {mad:.3f} bpm, identical samples there = {100 * ident:.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--n", type=int, default=8, help="women to sample for sections 2 and 4")
    a = ap.parse_args()
    ids, a_dir, b_dir = subjects(a.root)
    if not ids:
        sys.exit("original/PSG/*.edf not found under --root")
    print(f"{len(ids)} women found in original/PSG")
    events_section(ids, a_dir)
    timebase_section(ids, a_dir, a.n)
    annot_section(a.root, ids)
    hr_section(ids, a_dir, b_dir, a.n)
    print("\nDone. Copy the whole output and send it to me.")


if __name__ == "__main__":
    main()
