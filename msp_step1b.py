#!/usr/bin/env python3
"""
MSP step 1b  (run AFTER msp_inventory.py; keep both files in the same folder)

Answers four open questions from step 1:
  A. How are the 212 EDF files organised (two files per woman? which channels are in which file?)
  B. Where are the annotations (0 XML found -> probably the 229 CSV files)? What events do they contain?
  C. Fetal HR comes twice (FHR2, fetal_HR) and maternal HR several times (MHR2, HR, Pulse, pulse).
     Are they copies? Which one has the gaps? How are missing values coded?
  D. Is the 1 Hz fetal series really a 2-second average repeated (staircase)?

Privacy: rows of CSV files are printed ONLY for file types that occur >= 10 times (per-woman
annotation files). One-off files (e.g. the covariate table) show column names only.

Usage:
    python3 msp_step1b.py --root ~/msp --n 15
"""
import argparse
import csv
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_channel, read_edf_header  # noqa: E402

EVENTISH = re.compile(r"event|name|concept|type|stage|annot|desc|label|scored|position|body|sleep", re.I)
FETAL_LABELS = {"FHR2", "fetal_HR"}


def pattern(rel):
    return re.sub(r"\d+", "N", rel)


def all_files(root):
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            out.append((p, os.path.relpath(p, root)))
    return sorted(out)


def section(title):
    print("\n" + "=" * 8 + " " + title + " " + "=" * 8)


def file_patterns(files):
    section("A1. File name patterns (digits replaced by N)")
    groups = defaultdict(list)
    for p, rel in files:
        groups[pattern(rel)].append(rel)
    for pat, rels in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:25]:
        print(f"{len(rels):5d}  {pat}    e.g. {rels[0]}")
    if len(groups) > 25:
        print(f"... {len(groups) - 25} more patterns")
    return groups


def edf_types(files, root):
    section("A2. EDF 'types' (files grouped by identical channel list)")
    groups = defaultdict(list)
    for p, rel in files:
        if not p.lower().endswith(".edf"):
            continue
        try:
            h = read_edf_header(p)
        except Exception as e:  # noqa: BLE001
            print("cannot read", rel, e)
            continue
        key = tuple((s["label"], round(s["fs"], 3)) for s in h["signals"])
        groups[key].append((rel, h["duration_h"], p, h))
    for i, (key, items) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1])), 1):
        hrs = [x[1] for x in items]
        pats = Counter(pattern(os.path.dirname(x[0])) for x in items)
        print(f"\nType {i}: {len(items)} files, {len(key)} channels, hours median {statistics.median(hrs):.2f}")
        print(f"   folder(s): {dict(pats)}")
        print(f"   example  : {items[0][0]}")
        print("   channels : " + ", ".join(f"{lab}@{fs:g}" for lab, fs in key))
    return groups


def csv_discovery(files):
    section("B. CSV files (annotations?)")
    groups = defaultdict(list)
    for p, rel in files:
        if p.lower().endswith(".csv"):
            groups[pattern(rel)].append((p, rel))
    if not groups:
        print("no CSV files")
    for pat, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        p0, rel0 = items[0]
        with open(p0, newline="", errors="replace") as f:
            rd = csv.reader(f)
            header = next(rd, [])
            nrows = sum(1 for _ in rd)
        print(f"\n[{len(items):3d} files] {pat}")
        print(f"   example: {rel0}   ({nrows} data rows in example)")
        print(f"   columns ({len(header)}): {', '.join(header[:40])}{' ...' if len(header) > 40 else ''}")
        if len(items) >= 10:  # per-woman files: safe to show a few rows and event-like value counts
            with open(p0, newline="", errors="replace") as f:
                rd = csv.reader(f)
                next(rd, None)
                for k, row in enumerate(rd):
                    if k >= 3:
                        break
                    print("   row:", row[:12])
            cols = [c for c in header if EVENTISH.search(c)]
            for c in cols[:4]:
                cnt = Counter()
                nfiles = Counter()
                for p, _ in items:
                    seen = set()
                    with open(p, newline="", errors="replace") as f:
                        for r in csv.DictReader(f):
                            v = (r.get(c) or "").strip()
                            if len(v) <= 60:
                                cnt[v] += 1
                                seen.add(v)
                    for v in seen:
                        nfiles[v] += 1
                print(f"   values in column '{c}' (top 30; count / files):")
                for v, n in cnt.most_common(30):
                    print(f"       {v!r:48s} {n:7d} / {nfiles[v]}")


def hr_compare(groups, nmax, out_dir):
    section("C/D. Fetal / maternal HR channels")
    if np is None:
        print("numpy missing -> pip install numpy")
        return
    labels = ["FHR2", "fetal_HR", "MHR2", "HR"]
    chosen = []
    for key, items in groups.items():
        have = {lab for lab, _ in key}
        if set(labels) <= have:
            chosen += items
    chosen = sorted(chosen, key=lambda x: x[0])
    print(f"files containing all of {labels}: {len(chosen)}")
    if not chosen:
        return
    step = max(1, len(chosen) // nmax)
    chosen = chosen[::step][:nmax]
    rows = []
    for rel, hrs, p, h in chosen:
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        data = {lab: read_channel(p, h, idx[lab]) for lab in labels}
        for lab, x in data.items():
            ok = np.isfinite(x)
            xv = x[ok]
            lo, hi = (100, 180) if lab in FETAL_LABELS else (50, 130)
            vals, cnts = np.unique(np.round(xv, 1), return_counts=True)
            top = np.argsort(-cnts)[:3]
            pair_ok = ok[:-1] & ok[1:] & (x[:-1] > 0) & (x[1:] > 0)  # ignore gaps coded as 0
            consec = float(np.mean(x[:-1][pair_ok] == x[1:][pair_ok])) if pair_ok.any() else float("nan")
            rows.append({
                "file": rel, "label": lab, "n": len(x), "pct_nan": 100 * (1 - ok.mean()),
                "pct_zero": 100 * float(np.mean(xv == 0)) if len(xv) else float("nan"),
                "pct_in_range": 100 * float(np.mean((xv >= lo) & (xv <= hi))) if len(xv) else float("nan"),
                "median_nonzero": float(np.median(xv[xv > 0])) if (xv > 0).any() else float("nan"),
                "consec_equal": consec,
                "top_values": "; ".join(f"{vals[t]:g} ({100 * cnts[t] / len(xv):.0f}%)" for t in top) if len(xv) else "",
            })
        for a, b in (("FHR2", "fetal_HR"), ("MHR2", "HR")):
            xa, xb = data[a], data[b]
            m = min(len(xa), len(xb))
            xa, xb = xa[:m], xb[:m]
            both = np.isfinite(xa) & np.isfinite(xb) & (xa > 0) & (xb > 0)
            rows.append({
                "file": rel, "label": f"{a} vs {b}", "n": m,
                "pct_nan": 100 * float(np.mean(np.abs(xa - xb) < 1e-6)),  # reused column = % identical
                "pct_zero": float(np.corrcoef(xa[both], xb[both])[0, 1]) if both.sum() > 10 else float("nan"),
                "pct_in_range": float(np.median(np.abs(xa[both] - xb[both]))) if both.any() else float("nan"),
            })
    print("\nPer channel, median over the sampled files (n = %d files):" % len(chosen))
    print(f"{'channel':10s} {'%nan':>6s} {'%zero':>6s} {'%in range':>9s} {'median>0':>9s} {'consec=':>8s}  most common values (file 1)")
    first = chosen[0][0]
    for lab in labels:
        rr = [r for r in rows if r["label"] == lab]
        med = lambda k: statistics.median([r[k] for r in rr if r[k] == r[k]] or [float("nan")])  # noqa: E731
        ex = next(r["top_values"] for r in rr if r["file"] == first)
        print(f"{lab:10s} {med('pct_nan'):6.1f} {med('pct_zero'):6.1f} {med('pct_in_range'):9.1f} "
              f"{med('median_nonzero'):9.1f} {med('consec_equal'):8.2f}  {ex}")
    print("\nPairs (median over files): % identical samples | correlation (both >0) | median abs difference")
    for a, b in (("FHR2", "fetal_HR"), ("MHR2", "HR")):
        rr = [r for r in rows if r["label"] == f"{a} vs {b}"]
        f = lambda k: statistics.median([r[k] for r in rr if r[k] == r[k]] or [float("nan")])  # noqa: E731
        print(f"  {a} vs {b}: identical {f('pct_nan'):.1f}% | corr {f('pct_zero'):.3f} | median |diff| {f('pct_in_range'):.2f}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "step1b_hr_compare.csv")
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nper-file table: {path}")
    print("Reading guide: 'consec=' near 0.5 means each value is repeated twice (2-second average shown at 1 Hz);")
    print("near 0 means every second is a new value.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--n", type=int, default=15, help="how many files to sample for the HR comparison")
    a = ap.parse_args()
    files = all_files(a.root)
    print(f"{len(files)} files under {a.root}")
    file_patterns(files)
    groups = edf_types(files, a.root)
    csv_discovery(files)
    hr_compare(groups, a.n, a.out)
    print("\nDone. Copy the whole output and send it to me.")


if __name__ == "__main__":
    main()
