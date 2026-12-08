#!/usr/bin/env python3
"""
MSP step 2: fetal / maternal HR signal QC  (needs msp_inventory.py and msp_step1c.py in the same folder)

Why: step 1c showed that the 1 Hz HR channels (FHR2, MHR2) are full of zeros: about 50% even in a clean
recording, up to 90% in others. Before building the event table we must know
  (a) what the zeros are (every-other-sample zero fill? device off? fetal signal lost?),
  (b) how much usable fetal data each woman has DURING SLEEP,
  (c) whether the NSRR EDF (polysomnography/) is just a trimmed copy of the original EDF.

Definitions used here (change at the top if you disagree)
  - a sample is MISSING if value < 40 bpm (zero-coded gaps also appear as tiny negative numbers)
  - the recording is cut into 10-second bins; a bin is VALID for a channel if it holds >= 3 valid samples
  - fetal coverage = (bins where fetal AND maternal are valid) / (bins where maternal is valid)
    -> maternal channel is the 'device was on' reference, so device-off time is not blamed on the fetus

Usage:
    python3 msp_step2_qc.py --root ~/msp
    python3 msp_step2_qc.py --root ~/msp --exclude-file nsrr_bad_fetal_ecg.txt   # optional, see below
"""
import argparse
import csv
import os
import re
import statistics
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step1c import edf_start_tod, read_orig_csv  # noqa: E402

MISSING_BELOW = 40.0
MAX_VALID = 250.0
BIN_S = 10
MIN_PER_BIN = 3
SLEEP_TYPES = {"SLEEP-S1", "SLEEP-S2", "SLEEP-S3", "SLEEP-REM"}


def read_channel(path, hdr, idx):
    """Fast single-channel reader (memory-mapped: touches only the needed bytes of the ~0.5 GB files)."""
    nsamps = [s["nsamp"] for s in hdr["signals"]]
    rec_len, off, k = sum(nsamps), sum(nsamps[:idx]), nsamps[idx]
    mm = np.memmap(path, dtype="<i2", mode="r", offset=hdr["header_bytes"])
    n = min(hdr["n_records"], len(mm) // rec_len)
    d = np.asarray(mm[: n * rec_len].reshape(n, rec_len)[:, off:off + k]).reshape(-1).astype(float)
    s = hdr["signals"][idx]
    span = s["digmax"] - s["digmin"]
    gain = (s["physmax"] - s["physmin"]) / span if span != 0 else 1.0
    return (d - s["digmin"]) * gain + s["physmin"]


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8)


def valid(x):
    return np.isfinite(x) & (x >= MISSING_BELOW) & (x <= MAX_VALID)


def bin_valid(v, fs):
    k = int(round(BIN_S * fs))
    nb = len(v) // k
    return v[: nb * k].reshape(nb, k).sum(axis=1) >= MIN_PER_BIN


def analyse(sid, a_dir, keep_print):
    p = os.path.join(a_dir, sid + ".edf")
    h = read_edf_header(p)
    idx = {s["label"]: i for i, s in enumerate(h["signals"])}
    row = {"id": sid[4:], "edf_h": round(h["duration_h"], 2)}
    if "FHR2" not in idx or "MHR2" not in idx:
        row["note"] = "no FHR2/MHR2 channel"
        return row, None
    fs = h["signals"][idx["FHR2"]]["fs"]
    f, m = read_channel(p, h, idx["FHR2"]), read_channel(p, h, idx["MHR2"])
    n = min(len(f), len(m))
    f, m = f[:n], m[:n]
    vf, vm = valid(f), valid(m)
    mi = np.flatnonzero(vm)
    if len(mi) < 100:
        row["note"] = "maternal HR (device) almost empty"
        return row, None
    first, last = mi[0], mi[-1]
    row["monica_span_h"] = round((last - first) / fs / 3600, 2)
    row["pct_samples_valid_mat"] = round(100 * vm.mean(), 1)
    row["pct_samples_valid_fet"] = round(100 * vf.mean(), 1)
    # sampling pattern inside the maternal span
    seg = vm[first:last + 1]
    row["mat_valid_then_missing"] = round(float((seg[:-1] & ~seg[1:]).sum() / max(seg[:-1].sum(), 1)), 2)
    gaps = np.diff(mi)
    row["mat_median_step_samples"] = float(np.median(gaps))
    # 10-s bins
    bm, bf = bin_valid(vm, fs), bin_valid(vf, fs)
    nb = len(bm)
    sp = slice(first // int(BIN_S * fs), last // int(BIN_S * fs) + 1)
    row["fetal_cov_in_span"] = round(float((bm[sp] & bf[sp]).sum() / max(bm[sp].sum(), 1)), 3)
    # sleep epochs from the CSV (30-s rows, clock time -> seconds from EDF start)
    st = edf_start_tod(h)
    cpath = os.path.join(a_dir, sid + ".csv")
    sleep = np.zeros(nb, dtype=bool)
    ev = Counter()
    if st is not None and os.path.exists(cpath):
        for r in read_orig_csv(cpath):
            ev[r["type"]] += 1
            if r["type"] in SLEEP_TYPES and r["t0"] is not None:
                rel = (r["t0"] - st) % 86400
                b0 = int(rel // BIN_S)
                sleep[b0:b0 + int(30 // BIN_S)] = True
    row["sleep_h"] = round(sleep.sum() * BIN_S / 3600, 2)
    row["mat_cov_in_sleep"] = round(float((bm & sleep).sum() / max(sleep.sum(), 1)), 3)
    row["fetal_cov_in_sleep"] = round(float((bm & bf & sleep).sum() / max((bm & sleep).sum(), 1)), 3)
    row["usable_fetal_sleep_h"] = round(float((bm & bf & sleep).sum() * BIN_S / 3600), 2)
    fv = f[vf]
    row["fhr_median"] = round(float(np.median(fv)), 1) if len(fv) else ""
    row["fhr_pct_100_180"] = round(100 * float(np.mean((fv >= 100) & (fv <= 180))), 1) if len(fv) else ""
    row["n_arousal"] = ev["AROUSAL"] + ev["AROUSAL-RESP"] + ev["AROUSAL-LM"]
    row["n_resp_events"] = sum(ev[k] for k in ("HYPOPNEA", "HYPOPNEA-CENTRAL", "APNEA-OBSTRUCTIVE",
                                               "APNEA-CENTRAL", "APNEA-MIXED"))
    row["n_desat"] = ev["DESAT"]
    row["n_HR_Lag"] = ev["HR_Lag"] + ev["HR_Resampled_Lag"]
    sample = None
    if keep_print:
        k0 = int(mi[len(mi) // 2])
        sample = (k0, np.round(m[k0:k0 + 24], 0).astype(int).tolist(), np.round(f[k0:k0 + 24], 0).astype(int).tolist())
    return row, sample


def lag_scan(a, b, center, w=30):
    best = (None, 1e9, 0.0)
    for lag in range(center - w, center + w + 1):
        x, y = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
        mlen = min(len(x), len(y))
        if mlen < 600:
            continue
        x, y = x[:mlen], y[:mlen]
        v = valid(x) & valid(y)
        if v.sum() < 200:
            continue
        d = np.abs(x[v] - y[v])
        if d.mean() < best[1]:
            best = (lag, float(d.mean()), float(np.mean(d < 1e-6)))
    return best


def copy_check(ids, root, n):
    section("Copy check: is polysomnography/*.edf a trimmed copy of original/PSG/*.edf?")
    a_dir, b_dir = os.path.join(root, "original", "PSG"), os.path.join(root, "polysomnography")
    step = max(1, len(ids) // n)
    print("search window: header start offset +-30 s (step 1c searched +-900 s around zero, which missed most women)")
    for sid in ids[::step][:n]:
        pa, pb = os.path.join(a_dir, sid + ".edf"), os.path.join(b_dir, sid + ".edf")
        if not (os.path.exists(pa) and os.path.exists(pb)):
            continue
        ha, hb = read_edf_header(pa), read_edf_header(pb)
        ia = {s["label"]: i for i, s in enumerate(ha["signals"])}
        ib = {s["label"]: i for i, s in enumerate(hb["signals"])}
        if "MHR2" not in ia or "HR" not in ib:
            continue
        sa, sb = edf_start_tod(ha), edf_start_tod(hb)
        off = int(round((sb - sa + 43200) % 86400 - 43200))
        out = []
        for la, lb in (("MHR2", "HR"), ("FHR2", "fetal_HR")):
            lag, mad, ident = lag_scan(read_channel(pa, ha, ia[la]), read_channel(pb, hb, ib[lb]), off)
            out.append(f"{la}/{lb}: lag {lag} s, mean|diff| {mad:.3f}, identical {100 * ident:.0f}%")
        print(f"  {sid}: header offset {off} s | " + " | ".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--exclude-file", default=None,
                    help="text file containing the IDs that NSRR lists as 'insufficient fetal ECG quality'")
    ap.add_argument("--copy-n", type=int, default=8)
    a = ap.parse_args()
    if np is None:
        sys.exit("numpy is required: pip install numpy")
    a_dir = os.path.join(a.root, "original", "PSG")
    ids = sorted(f[:-4] for f in os.listdir(a_dir) if f.endswith(".edf"))
    nsrr_bad = set()
    if a.exclude_file:
        nsrr_bad = {"S" + m.group(1) for m in re.finditer(r"S?(\d{3})", open(a.exclude_file).read())}
        print(f"{len(nsrr_bad)} IDs read from {a.exclude_file}")

    rows, samples = [], []
    for i, sid in enumerate(ids):
        row, sample = analyse(sid, a_dir, keep_print=len(samples) < 3)
        row["nsrr_flagged_bad"] = int(row["id"] in nsrr_bad) if nsrr_bad else ""
        rows.append(row)
        if sample:
            samples.append((row["id"], sample))
        if (i + 1) % 20 == 0:
            print(f"  ... {i + 1}/{len(ids)} women read")
    keys = ["id", "edf_h", "monica_span_h", "sleep_h", "pct_samples_valid_mat", "pct_samples_valid_fet",
            "mat_valid_then_missing", "mat_median_step_samples", "fetal_cov_in_span", "mat_cov_in_sleep",
            "fetal_cov_in_sleep", "usable_fetal_sleep_h", "fhr_median", "fhr_pct_100_180", "n_arousal",
            "n_resp_events", "n_desat", "n_HR_Lag", "nsrr_flagged_bad", "note"]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "step2_qc.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    ok = [r for r in rows if "fetal_cov_in_sleep" in r]
    section("1. What are the zeros?  (raw samples, 24 consecutive seconds from mid-recording)")
    for sid, (k0, m, f) in samples:
        print(f"  {sid} from sample {k0}:")
        print(f"     MHR2: {m}")
        print(f"     FHR2: {f}")
    pat = [r["mat_valid_then_missing"] for r in ok]
    stp = [r["mat_median_step_samples"] for r in ok]
    print(f"\n  maternal: P(next sample missing | this sample valid) median {statistics.median(pat):.2f}; "
          f"median step between valid samples {statistics.median(stp):.1f} sample(s)")
    print("  -> ~1.0 and step 2 means every other sample is zero-filled (a 0.5 Hz series stored at 1 Hz);")
    print("     ~0.0 and step 1 means contiguous 1 Hz data.")

    section("2. Coverage per woman (full table: %s)" % path)
    print(f"women read: {len(rows)}; with HR channels and a usable device span: {len(ok)}; "
          f"without: {[r['id'] + ':' + r.get('note', '') for r in rows if 'fetal_cov_in_sleep' not in r]}")
    q = lambda k, p: float(np.percentile([r[k] for r in ok], p))  # noqa: E731
    for k, lab in (("monica_span_h", "Monica span (h)"), ("sleep_h", "sleep (h)"),
                   ("mat_cov_in_sleep", "device on during sleep (fraction)"),
                   ("fetal_cov_in_sleep", "FETAL coverage during sleep (fraction)"),
                   ("usable_fetal_sleep_h", "usable fetal sleep (h)")):
        print(f"  {lab:40s} p10 {q(k, 10):6.2f} | median {q(k, 50):6.2f} | p90 {q(k, 90):6.2f}")
    print("\n  women with fetal coverage during sleep >= threshold:")
    for t in (0.9, 0.8, 0.7, 0.6, 0.5, 0.3):
        print(f"     >= {t:.1f}: {sum(r['fetal_cov_in_sleep'] >= t for r in ok):3d}")
    print(f"  women with device on for < 50% of sleep: {sum(r['mat_cov_in_sleep'] < 0.5 for r in ok)}")
    lag_rows = [r for r in ok if r["n_HR_Lag"]]
    print(f"  women with HR_Lag / HR_Resampled_Lag events: {len(lag_rows)} "
          f"(their median fetal coverage {statistics.median([r['fetal_cov_in_sleep'] for r in lag_rows]) if lag_rows else float('nan'):.2f}"
          f" vs {statistics.median([r['fetal_cov_in_sleep'] for r in ok if not r['n_HR_Lag']]):.2f} for the rest)")
    if nsrr_bad:
        bad = [r for r in ok if r["nsrr_flagged_bad"] == 1]
        good = [r for r in ok if r["nsrr_flagged_bad"] == 0]
        print(f"\n  NSRR-flagged (n={len(bad)}): median fetal coverage {statistics.median([r['fetal_cov_in_sleep'] for r in bad]):.2f}, "
              f"max {max(r['fetal_cov_in_sleep'] for r in bad):.2f}")
        print(f"  not flagged (n={len(good)}): median {statistics.median([r['fetal_cov_in_sleep'] for r in good]):.2f}, "
              f"min {min(r['fetal_cov_in_sleep'] for r in good):.2f}")
        print("  -> a threshold that separates these two groups tells us what 'usable' meant in the original paper.")

    copy_check(ids, a.root, a.copy_n)
    print("\nDone. Copy the whole output and send it to me (the CSV stays on your machine).")


if __name__ == "__main__":
    main()
