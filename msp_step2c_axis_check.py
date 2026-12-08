#!/usr/bin/env python3
"""
MSP step 2c: final check of the HR time axis, for ALL women  (needs msp_inventory.py, msp_step1c.py, msp_step2_qc.py)

Evidence so far (12 women): valid MHR2 starts at 0.00 h and 2 x span = 0.95-0.99 x EDF length in every one;
in 5 of 12 the Pulse match locked onto 'scale 2' at an offset of 2-3 s. The other 7 gave no clear peak, probably
because a 20-minute window of slowly varying heart rate matches almost anything.

This script removes that weakness:
  A. structure: first valid sample and 2 x span / EDF length for all women
  B. whole-night match against the oximeter Pulse after removing slow trends (31-sample moving average), for
        scale 1:  MHR2[i] <-> Pulse second (i + a)       scale 2:  MHR2[i] <-> Pulse second (2 i + a),  a = -20..20 s
     plus the best offset a in each third of the night (a changing a would mean a drift, i.e. scale not exactly 2)
  C. (optional) fetal coverage inside the Monica span for the 22 women NSRR flags as 'insufficient fetal ECG':
     tells us what 'usable' meant. This number does not depend on the time axis.

Usage:
    python3 msp_step2c_axis_check.py --root ~/msp --exclude-file nsrr_bad_fetal_ecg.txt
"""
import argparse
import csv
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step2_qc import bin_valid, read_channel, valid  # noqa: E402

A = 20
W = 31


def interp_fill(x, ok):
    if ok.sum() < 2:
        return np.zeros_like(x)
    i = np.arange(len(x))
    return np.interp(i, i[ok], x[ok])


def hp(z):
    return z - np.convolve(z, np.ones(W) / W, mode="same")


def best_over_lags(xh, vm_seg, idxs, s, pu_f, okp, lags=range(-A, A + 1)):
    best = (None, float("nan"))
    for a in lags:
        j = s * idxs + a
        keep = (j >= 0) & (j < len(pu_f))
        if keep.sum() < 600:
            continue
        yh = hp(pu_f[j[keep]])
        mask = vm_seg[keep] & okp[j[keep]]
        if mask.sum() < 300:
            continue
        r = float(np.corrcoef(xh[keep][mask], yh[mask])[0, 1])
        if r == r and (best[0] is None or r > best[1]):
            best = (a, r)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--exclude-file", default=None, help="IDs of the recordings flagged by NSRR (22 women)")
    ap.add_argument("--show", type=int, default=25, help="rows to print (all rows go to the CSV)")
    a = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    d = os.path.join(a.root, "original", "PSG")
    ids = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".edf"))
    flagged = set()
    if a.exclude_file:
        flagged = {"S" + m.group(1) for m in re.finditer(r"S?(\d{3})", open(a.exclude_file).read())}
        print(f"{len(flagged)} flagged IDs read (expect 22)")

    rows = []
    for n_done, sid in enumerate(ids, 1):
        p = os.path.join(d, sid + ".edf")
        h = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        row = {"id": sid[4:], "edf_h": round(h["duration_h"], 2)}
        if not all(k in idx for k in ("MHR2", "FHR2", "Pulse")):
            row["note"] = "no HR channels"
            rows.append(row)
            continue
        m = read_channel(p, h, idx["MHR2"])
        f = read_channel(p, h, idx["FHR2"])
        vm, vf = valid(m), valid(f)
        mi = np.flatnonzero(vm)
        if len(mi) < 2000:
            row["note"] = "maternal HR almost empty"
            rows.append(row)
            continue
        first, last = int(mi[0]), int(mi[-1])
        row["first_valid_h"] = round(first / 3600, 3)
        row["span_h"] = round((last - first) / 3600, 2)
        row["ratio_2span_edf"] = round(2 * (last - first) / 3600 / h["duration_h"], 3)
        # C: fetal coverage inside the span (time-axis independent)
        bm, bf = bin_valid(vm, 1.0), bin_valid(vf, 1.0)
        sp = slice(first // 10, last // 10 + 1)
        row["fetal_cov_in_span"] = round(float((bm[sp] & bf[sp]).sum() / max(bm[sp].sum(), 1)), 3)
        row["nsrr_flagged"] = int(row["id"] in flagged) if flagged else ""
        # B: Pulse match
        pu = read_channel(p, h, idx["Pulse"])
        k = int(round(h["signals"][idx["Pulse"]]["fs"]))
        pu1 = pu[: (len(pu) // k) * k].reshape(-1, k).mean(axis=1)
        okp = valid(pu1)
        if okp.mean() >= 0.5:
            pu_f = interp_fill(pu1, okp)
            idxs = np.arange(first, last + 1)
            vm_seg = vm[first:last + 1]
            xh = hp(interp_fill(m[first:last + 1], vm_seg))
            a1, r1 = best_over_lags(xh, vm_seg, idxs, 1, pu_f, okp)
            a2, r2 = best_over_lags(xh, vm_seg, idxs, 2, pu_f, okp)
            n = len(idxs)
            thirds = []
            for t in range(3):
                sl = slice(t * n // 3, (t + 1) * n // 3)
                thirds.append(best_over_lags(xh[sl], vm_seg[sl], idxs[sl], 2, pu_f, okp)[0])
            row.update({"r_scale1": round(r1, 3), "a_scale1": a1, "r_scale2": round(r2, 3), "a_scale2": a2,
                        "a2_thirds": "/".join(str(t) for t in thirds)})
            verdict = "unclear"
            if r2 > 0.3 and r2 - r1 > 0.15:
                verdict = "scale 2"
            elif r1 > 0.3 and r1 - r2 > 0.15:
                verdict = "scale 1"
            row["verdict"] = verdict
        else:
            row["note"] = "pulse mostly invalid"
        rows.append(row)
        if n_done % 20 == 0:
            print(f"  ... {n_done}/{len(ids)} women")

    os.makedirs(a.out, exist_ok=True)
    keys = ["id", "edf_h", "first_valid_h", "span_h", "ratio_2span_edf", "r_scale1", "a_scale1", "r_scale2",
            "a_scale2", "a2_thirds", "verdict", "fetal_cov_in_span", "nsrr_flagged", "note"]
    path = os.path.join(a.out, "step2c_axis_check.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if "ratio_2span_edf" in r]
    print("\n======== A. Structure (all women with a maternal HR span: %d) ========" % len(ok))
    rr = sorted(r["ratio_2span_edf"] for r in ok)
    fv = [r["first_valid_h"] for r in ok]
    print(f"  2 x span / EDF length: p10 {rr[len(rr) // 10]:.2f} | median {statistics.median(rr):.2f} | "
          f"p90 {rr[int(0.9 * (len(rr) - 1))]:.2f} | max {rr[-1]:.2f}")
    print(f"  valid data starts before 3 minutes: {sum(x < 0.05 for x in fv)} of {len(fv)}")
    print("  (if the axis were right and the device simply stopped, a ratio of exactly ~1 for everyone would be a coincidence)")

    print("\n======== B. Whole-night match with Pulse (high-passed) ========")
    print(f"{'woman':7s} {'EDF h':>6s} {'ratio':>6s} | {'scale1 r':>8s} {'a':>4s} | {'scale2 r':>8s} {'a':>4s} {'a per third':>13s} | verdict")
    bm_rows = [r for r in rows if "verdict" in r]
    step = max(1, len(bm_rows) // a.show)
    for r in bm_rows[::step][: a.show]:
        print(f"{r['id']:7s} {r['edf_h']:6.2f} {r['ratio_2span_edf']:6.2f} | {r['r_scale1']:8.2f} {r['a_scale1']:4d} | "
              f"{r['r_scale2']:8.2f} {r['a_scale2']:4d} {r['a2_thirds']:>13s} | {r['verdict']}")
    vc = {}
    for r in bm_rows:
        vc[r["verdict"]] = vc.get(r["verdict"], 0) + 1
    print(f"\n  verdicts over {len(bm_rows)} women: {vc}")
    s2 = [r for r in bm_rows if r["verdict"] == "scale 2"]
    if s2:
        aa = [r["a_scale2"] for r in s2]
        print(f"  scale-2 winners: best offset a  median {statistics.median(aa):.0f} s, p10 {np.percentile(aa, 10):.0f}, "
              f"p90 {np.percentile(aa, 90):.0f}; median r {statistics.median(r['r_scale2'] for r in s2):.2f}")
        drift = [max(map(int, r['a2_thirds'].split('/'))) - min(map(int, r['a2_thirds'].split('/')))
                 for r in s2 if 'None' not in r['a2_thirds']]
        if drift:
            print(f"  offset change between first and last third (max-min): median {statistics.median(drift):.0f} s, "
                  f"p90 {np.percentile(drift, 90):.0f} s  (small = scale is exactly 2)")

    print("\n======== C. Fetal coverage inside the Monica span (time-axis independent) ========")
    if flagged:
        bad = [r["fetal_cov_in_span"] for r in ok if r["nsrr_flagged"] == 1]
        good = [r["fetal_cov_in_span"] for r in ok if r["nsrr_flagged"] == 0]
        print(f"  NSRR-flagged (n={len(bad)} with HR channels): median {statistics.median(bad):.2f}, max {max(bad):.2f}")
        print(f"  not flagged  (n={len(good)}): median {statistics.median(good):.2f}, min {min(good):.2f}")
        best = min(((sum(b >= t for b in bad) + sum(g < t for g in good)), t) for t in np.arange(0.05, 0.96, 0.05))
        print(f"  threshold that best separates the two groups: {best[1]:.2f} (misclassified: {best[0]})")
        no_ch = [r["id"] for r in rows if r.get("note") == "no HR channels"]
        print(f"  women without HR channels: {no_ch}  (flagged by NSRR: {[i for i in no_ch if i in flagged]})")
    else:
        q = np.percentile([r["fetal_cov_in_span"] for r in ok], [10, 50, 90])
        print(f"  fetal coverage in span: p10 {q[0]:.2f} | median {q[1]:.2f} | p90 {q[2]:.2f}  (no --exclude-file given)")
    print(f"\nPer-woman table: {path}\nDone. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
