#!/usr/bin/env python3
"""
MSP step 3a: event table + feasibility funnel on the CORRECTED time axis
(needs msp_inventory.py, msp_step1c.py, msp_step2_qc.py in the same folder; reads the step 2c CSV)

Time axis (confirmed in step 2c: scale 2 for 100/103 women, offset a = 2 s median, no drift):
    HR sample i  <->  seconds from EDF start  t = 2*i + a_w      (one sample = one 2-s average, 0.5 Hz)
a_w = the woman's own offset from msp_inventory_out/step2c_axis_check.csv (if its r >= 0.5), else the cohort median.

What it does
  1. Marks which valid fetal samples are real and which were INTERPOLATED by the original authors
     (collinear runs: the second difference is ~0 for >= 2 consecutive samples). Prints a run-length histogram so we
     can see whether the rule behaves (interpolated gaps are < 16 s, i.e. at most 7 samples).
  2. Re-computes usable fetal data during sleep with the right axis (the paper reports ~280 min in N1-REM).
  3. Builds the table of respiratory events (hypopnea / apnea) with
        arousal in [start, end+15 s]  (AROUSAL-RESP or other)     desaturation onset in [start, end+45 s]
        class H+A+, H+A-, H-A+, H-A-    isolation (no other respiratory event in [start-30 s, end+60 s])
        SpO2 / nasal-flow artifact in [start-10 s, end+45 s]      HR_Lag in [start-60 s, end+60 s]
        sleep stage, body position, fetal coverage in baseline [-40,-10 s] and response [start, end+30 s]
  4. Counts how many events survive each filter (the funnel), by class, and how many matched
     no-event control windows exist per event (same woman, same stage group, same position group).
  5. Same funnel for isolated spontaneous arousals (comparison class).

Usage:
    python3 msp_step3a_events.py --root ~/msp --exclude-file nsrr_bad_fetal_ecg.txt
"""
import argparse
import bisect
import csv
import os
import re
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step1c import edf_start_tod, read_orig_csv  # noqa: E402
from msp_step2_qc import read_channel, valid  # noqa: E402

SLEEP = {"SLEEP-S1", "SLEEP-S2", "SLEEP-S3", "SLEEP-REM"}
RESP = ("HYPOPNEA", "HYPOPNEA-CENTRAL", "APNEA-OBSTRUCTIVE", "APNEA-CENTRAL", "APNEA-MIXED")
AROUS = ("AROUSAL", "AROUSAL-RESP", "AROUSAL-LM")
POSITIONS = ("POSITION-SUPINE", "POSITION-LEFT", "POSITION-RIGHT", "POSITION-PRONE", "POSITION-UPRIGHT", "POSITION-UNKNOWN")
COV_MIN = 0.8


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8)


# ------------------------------------------------------------------------------------------ signals
def interp_flag(x, v, thr=0.02, minrun=2):
    """True for valid samples that sit inside a collinear run (= linearly interpolated by the authors)."""
    n = len(x)
    col = np.zeros(n, bool)
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    col[1:-1] = (np.abs(d2) < thr) & v[2:] & v[1:-1] & v[:-2]
    pad = np.r_[False, col, False].astype(int)
    dd = np.diff(pad)
    st, en = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
    flag = np.zeros(n, bool)
    lens = []
    for s, e in zip(st, en):
        if e - s >= minrun:
            flag[s:e] = True
            lens.append(int(e - s))
    return flag, lens


def window_cov(cs, a, lo, hi, n):
    """fraction of expected 2-s samples inside [lo,hi] (seconds) that are 'real'. cs = cumsum with leading 0."""
    i0 = int(np.ceil((lo - a) / 2.0))
    i1 = int(np.floor((hi - a) / 2.0))
    exp = max(i1 - i0 + 1, 1)
    c0, c1 = min(max(i0, 0), n), min(max(i1 + 1, 0), n)
    return max(int(cs[c1] - cs[c0]), 0) / exp


def cov_vec(cs, a, lo, hi, n):
    i0 = np.ceil((lo - a) / 2.0).astype(int)
    i1 = np.floor((hi - a) / 2.0).astype(int)
    exp = np.maximum(i1 - i0 + 1, 1)
    c0, c1 = np.clip(i0, 0, n), np.clip(i1 + 1, 0, n)
    return np.maximum(cs[c1] - cs[c0], 0) / exp


# ------------------------------------------------------------------------------------------ events
def load_events(path, st):
    ev = defaultdict(list)
    for r in read_orig_csv(path):
        if r["t0"] is None:
            continue
        s = (r["t0"] - st) % 86400
        d = (r["t1"] - r["t0"]) % 86400 if r["t1"] is not None else 0.0
        ev[r["type"]].append((s, s + d, r["loc"]))
    for k in ev:
        ev[k].sort()
    return ev


def arr(ev, types, loc_prefixes=None):
    rows = [x for t in types for x in ev.get(t, []) if loc_prefixes is None or x[2].startswith(loc_prefixes)]
    rows.sort()
    if not rows:
        return np.zeros(0), np.zeros(0)
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def overlaps(S, E, lo, hi):
    return bool(len(S)) and bool(np.any((S <= hi) & (E >= lo)))


def onset_in(S, lo, hi):
    return bool(len(S)) and bool(np.any((S >= lo) & (S <= hi)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--axis-csv", default=None, help="default: <out>/step2c_axis_check.csv")
    ap.add_argument("--exclude-file", default=None)
    ap.add_argument("--max-women", type=int, default=0, help="debug: only the first N women")
    args = ap.parse_args()
    if np is None:
        sys.exit("numpy required")

    d = os.path.join(args.root, "original", "PSG")
    ids = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".edf"))
    if args.max_women:
        ids = ids[: args.max_women]
    flagged = set()
    if args.exclude_file:
        flagged = {"S" + m.group(1) for m in re.finditer(r"S?(\d{3})", open(args.exclude_file).read())}
        print(f"{len(flagged)} NSRR-flagged IDs will be excluded from the funnel (expect 22)")
    axis_csv = args.axis_csv or os.path.join(args.out, "step2c_axis_check.csv")
    axis = {}
    if os.path.exists(axis_csv):
        for r in csv.DictReader(open(axis_csv)):
            try:
                axis[r["id"]] = (int(r["a_scale2"]), float(r["r_scale2"]))
            except (ValueError, KeyError):
                pass
    good_a = [a for a, r in axis.values() if r >= 0.5]
    a_default = int(round(statistics.median(good_a))) if good_a else 2
    print(f"axis offsets: {len(good_a)} women with r>=0.5 (median a = {a_default} s); others use {a_default} s")

    ev_rows, women_stats, run_f, run_m = [], [], [], []
    ctrl_all = {}
    for n_done, sid in enumerate(ids, 1):
        w = sid[4:]
        p = os.path.join(d, sid + ".edf")
        h = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        if "FHR2" not in idx or "MHR2" not in idx:
            continue
        a, r = axis.get(w, (a_default, 0.0))
        if r < 0.5:
            a = a_default
        f, m = read_channel(p, h, idx["FHR2"]), read_channel(p, h, idx["MHR2"])
        vf, vm = valid(f), valid(m)
        if vm.sum() < 2000:
            continue
        n = len(f)
        iflag, lens_f = interp_flag(f, vf)
        _, lens_m = interp_flag(m, vm)
        run_f += lens_f
        run_m += lens_m
        real = vf & ~iflag
        cs_real = np.r_[0, np.cumsum(real)]
        cs_valid = np.r_[0, np.cumsum(vf)]
        cs_m = np.r_[0, np.cumsum(vm)]
        st = edf_start_tod(h)
        cpath = os.path.join(d, sid + ".csv")
        if st is None or not os.path.exists(cpath):
            continue
        ev = load_events(cpath, st)
        dur_s = h["duration_h"] * 3600
        # stage epochs / positions
        eps = sorted((s, t) for t in SLEEP for (s, _, _) in ev.get(t, []))
        ep_s = [e[0] for e in eps]
        ep_t = [e[1] for e in eps]
        wake_s = [s for (s, _, _) in ev.get("SLEEP-S0", [])]
        pos = sorted((s, t) for t in POSITIONS for (s, _, _) in ev.get(t, []))
        pos_s = [x[0] for x in pos]
        pos_t = [x[1] for x in pos]

        def stage_at(t):
            j = bisect.bisect_right(ep_s, t) - 1
            return ep_t[j] if j >= 0 and t < ep_s[j] + 31 else None

        def pos_at(t):
            j = bisect.bisect_right(pos_s, t) - 1
            return pos_t[j] if j >= 0 else "POSITION-UNKNOWN"

        # usable fetal sleep time with the corrected axis
        if ep_s:
            es = np.array(ep_s)
            nv = cov_vec(cs_valid, a, es, es + 30 - 1e-6, n) * 15
            nr = cov_vec(cs_real, a, es, es + 30 - 1e-6, n) * 15
            nm = cov_vec(cs_m, a, es, es + 30 - 1e-6, n) * 15
            women_stats.append({"id": w, "sleep_h": len(es) * 30 / 3600,
                                "valid_h": float(nv.sum() * 2 / 3600), "real_h": float(nr.sum() * 2 / 3600),
                                "mat_h": float(nm.sum() * 2 / 3600), "interp_pct": 100 * float(iflag.sum() / max(vf.sum(), 1)),
                                "flagged": int(w in flagged)})
        resp_rows = sorted((x[0], x[1], t) for t in RESP for x in ev.get(t, []))
        RS = np.array([x[0] for x in resp_rows])
        RE = np.array([x[1] for x in resp_rows])
        RT = [x[2] for x in resp_rows]
        AS_r, AE_r = arr(ev, ("AROUSAL-RESP",))
        AS_o, AE_o = arr(ev, ("AROUSAL", "AROUSAL-LM"))
        AS_a, AE_a = arr(ev, AROUS)
        DS, _ = arr(ev, ("DESAT",))
        XS, XE = arr(ev, ("SIGNAL-ARTIFACT",), ("SpO2", "Resp."))
        LS, LE = arr(ev, ("HR_Lag", "HR_Resampled_Lag"))
        PS = np.array(pos_s)
        # forbidden mask on a 1-s grid for control windows
        grid = int(dur_s) + 1
        bad = np.zeros(grid + 200, bool)
        for S_, E_ in ((RS, RE), (AS_a, AE_a), (XS, XE), (LS, LE)):
            for s0, e0 in zip(S_, E_):
                bad[max(int(s0 - 90), 0): max(int(e0 + 60), 0) + 1] = True
        for s0 in list(DS) + list(PS):
            bad[max(int(s0 - 90), 0): max(int(s0 + 60), 0) + 1] = True
        # control candidates every 30 s inside sleep
        ts = np.array([s for s in ep_s if s > 60 and s < dur_s - 100], dtype=float)
        ctrl = []
        if len(ts):
            c_ok = cov_vec(cs_real, a, ts - 40, ts + 60, n) >= COV_MIN
            for t, ok in zip(ts, c_ok):
                stg = stage_at(t)
                if ok and stg and not bad[int(t)]:
                    ctrl.append(("REM" if stg == "SLEEP-REM" else "NREM", "supine" if pos_at(t) == "POSITION-SUPINE" else "other"))
        ctrl_all[w] = Counter(ctrl)

        # respiratory events
        for k, (s0, e0) in enumerate(zip(RS, RE)):
            typ = RT[k]
            ar_r = onset_in(AS_r, s0, e0 + 15)
            ar_o = onset_in(AS_o, s0, e0 + 15)
            des = onset_in(DS, s0, e0 + 45)
            other = np.delete(np.arange(len(RS)), k)
            iso = not overlaps(RS[other], RE[other], s0 - 30, e0 + 60)
            art = overlaps(XS, XE, s0 - 10, e0 + 45)
            lag = overlaps(LS, LE, s0 - 60, e0 + 60)
            stg = stage_at(s0)
            cB = window_cov(cs_real, a, s0 - 40, s0 - 10, n)
            cR = window_cov(cs_real, a, s0, e0 + 30, n)
            ev_rows.append({
                "id": w, "type": typ, "start_s": round(s0, 1), "end_s": round(e0, 1), "dur_s": round(e0 - s0, 1),
                "stage": stg or "", "in_sleep": int(bool(stg)), "pos": pos_at(s0),
                "ar_resp": int(ar_r), "ar_other": int(ar_o), "desat": int(des),
                "cls": ("H+" if des else "H-") + ("A+" if (ar_r or ar_o) else "A-"),
                "isolated": int(iso), "artifact": int(art), "hr_lag": int(lag), "covB": round(cB, 2), "covR": round(cR, 2),
                "cov_ok": int(cB >= COV_MIN and cR >= COV_MIN), "flagged": int(w in flagged), "kind": "resp"})
        # isolated spontaneous arousals
        SA, EA = arr(ev, ("AROUSAL",))
        for k, (s0, e0) in enumerate(zip(SA, EA)):
            oth = np.delete(np.arange(len(AS_a)), np.flatnonzero(np.isclose(AS_a, s0)))
            iso = (not overlaps(RS, RE, s0 - 30, e0 + 30)) and (not overlaps(AS_a[oth], AE_a[oth], s0 - 30, e0 + 60)) \
                and not onset_in(DS, s0 - 10, e0 + 45)
            stg = stage_at(s0)
            cB = window_cov(cs_real, a, s0 - 40, s0 - 10, n)
            cR = window_cov(cs_real, a, s0, e0 + 30, n)
            ev_rows.append({
                "id": w, "type": "AROUSAL", "start_s": round(s0, 1), "end_s": round(e0, 1), "dur_s": round(e0 - s0, 1),
                "stage": stg or "", "in_sleep": int(bool(stg)), "pos": pos_at(s0), "cls": "spont",
                "isolated": int(iso), "artifact": int(overlaps(XS, XE, s0 - 10, e0 + 45)),
                "hr_lag": int(overlaps(LS, LE, s0 - 60, e0 + 60)), "covB": round(cB, 2), "covR": round(cR, 2),
                "cov_ok": int(cB >= COV_MIN and cR >= COV_MIN), "flagged": int(w in flagged), "kind": "arousal"})
        if n_done % 20 == 0:
            print(f"  ... {n_done}/{len(ids)} women")

    # ------------------------------------------------------------------ reports
    section("1. Interpolation rule check (collinear runs among valid samples)")
    for lab, lens in (("fetal  ", run_f), ("maternal", run_m)):
        c = Counter(min(x, 12) for x in lens)
        print(f"  {lab}: {len(lens)} runs; run length 2..12+: " + ", ".join(f"{k}:{c.get(k, 0)}" for k in range(2, 13)))
    print("  expected if the authors interpolated gaps < 16 s: lengths 2..7 only, a sharp drop after 7")
    ok_w = [x for x in women_stats if not x["flagged"]]
    section("2. Usable fetal data during sleep with the corrected axis (women not flagged: %d)" % len(ok_w))
    for k, lab in (("sleep_h", "sleep (N1-REM) h"), ("mat_h", "maternal HR valid in sleep h"),
                   ("valid_h", "fetal valid in sleep h (incl. interpolated)"), ("real_h", "fetal REAL in sleep h"),
                   ("interp_pct", "% of valid fetal samples interpolated")):
        v = np.percentile([x[k] for x in ok_w], [10, 50, 90])
        print(f"  {lab:46s} p10 {v[0]:5.2f} | median {v[1]:5.2f} | p90 {v[2]:5.2f}")
    print("  paper (DiPietro 2021, Table 2): about 281 min = 4.7 h usable fetal data in N1+N2+N3+REM")

    resp = [r for r in ev_rows if r["kind"] == "resp"]
    section("3. Funnel for respiratory events (primary cohort: not NSRR-flagged)")
    steps = [("all annotated respiratory events", lambda r: True),
             ("woman not flagged by NSRR", lambda r: not r["flagged"]),
             ("in sleep (stage != wake)", lambda r: r["in_sleep"]),
             ("isolated (no other event -30/+60 s)", lambda r: r["isolated"]),
             ("no SpO2/nasal artifact, no HR_Lag", lambda r: not r["artifact"] and not r["hr_lag"]),
             ("fetal real coverage >= 80% (baseline and response)", lambda r: r["cov_ok"])]
    cur = resp
    print(f"  {'step':56s} {'events':>7s} {'women':>6s}")
    for lab, fn in steps:
        cur = [r for r in cur if fn(r)]
        print(f"  {lab:56s} {len(cur):7d} {len({r['id'] for r in cur}):6d}")
    final = cur
    print("\n  final events by class (arousal A, desaturation H):")
    for c in ("H+A+", "H+A-", "H-A+", "H-A-"):
        rr = [r for r in final if r["cls"] == c]
        wc = Counter(r["id"] for r in rr)
        print(f"    {c}: {len(rr):5d} events, {len(wc):3d} women, {sum(v >= 3 for v in wc.values()):3d} women with >=3")
    print("  by type: " + str(dict(Counter(r["type"] for r in final))))
    print("  by stage: " + str(dict(Counter(r["stage"] for r in final))))
    print("  by position: " + str(dict(Counter(r["pos"] for r in final))))
    print("  AROUSAL-RESP present among final events: %d of %d" % (sum(r["ar_resp"] for r in final), len(final)))

    section("4. Matched control windows (same woman, same REM/NREM, same supine/other, no event within -90/+60 s)")
    n_ctrl = []
    for r in final:
        key = ("REM" if r["stage"] == "SLEEP-REM" else "NREM", "supine" if r["pos"] == "POSITION-SUPINE" else "other")
        n_ctrl.append(ctrl_all.get(r["id"], Counter()).get(key, 0))
        r["n_ctrl"] = n_ctrl[-1]
    tot_ctrl = sum(sum(c.values()) for w, c in ctrl_all.items() if w not in flagged)
    print(f"  control candidates in total (not flagged): {tot_ctrl}")
    if n_ctrl:
        v = np.array(n_ctrl)
        print(f"  matched controls per final event: median {np.median(v):.0f}, p10 {np.percentile(v, 10):.0f}; "
              f"events with >=5: {100 * np.mean(v >= 5):.0f}%, >=10: {100 * np.mean(v >= 10):.0f}%")

    section("5. Funnel for isolated spontaneous arousals (type AROUSAL only)")
    ar = [r for r in ev_rows if r["kind"] == "arousal"]
    cur = ar
    for lab, fn in (("all AROUSAL events", lambda r: True), ("woman not flagged", lambda r: not r["flagged"]),
                    ("in sleep", lambda r: r["in_sleep"]), ("isolated (no resp event/arousal/desat nearby)", lambda r: r["isolated"]),
                    ("no artifact, no HR_Lag", lambda r: not r["artifact"] and not r["hr_lag"]),
                    ("fetal real coverage >= 80%", lambda r: r["cov_ok"])):
        cur = [r for r in cur if fn(r)]
        print(f"  {lab:50s} {len(cur):7d} events {len({r['id'] for r in cur}):4d} women")

    os.makedirs(args.out, exist_ok=True)
    keys = ["id", "kind", "type", "cls", "start_s", "end_s", "dur_s", "stage", "pos", "ar_resp", "ar_other", "desat",
            "isolated", "artifact", "hr_lag", "covB", "covR", "cov_ok", "n_ctrl", "in_sleep", "flagged"]
    path = os.path.join(args.out, "step3a_events.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(ev_rows)
    print(f"\nEvent table: {path}  ({len(ev_rows)} rows)\nDone. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
