#!/usr/bin/env python3
"""
MSP step 4: the pre-specified analysis (first time any fHR value is related to an event)
(needs msp_inventory.py, msp_step1c.py, msp_step2_qc.py, msp_step3a_events.py; reads step2c / step3a / step3c outputs)

GATE: the script refuses to run unless you give it the saved, dated copy of the analysis plan (--plan-file). It records
the file's SHA-256 hash and modification time in the results log, so "the plan existed before the results" can be shown.

What it does, exactly as written in the plan
  1. Matched controls: up to 10 per event, same woman, same REM/NREM and supine/other group, quiet for [-90,+60] s,
     random draw with seed 2027; each control borrows its event's duration d; controls whose exact windows have < 80%
     valid fHR samples are dropped; events with < 3 usable controls are dropped.
  2. Windows: baseline B = [t0-40, t0-10], response R = [t0, t0+d+30]  (seconds; sample i is at 2*i + a_w).
  3. Outcomes per event and control:  dMean = mean(R) - mean(B);  dSD = SD(R) - SD(B)   (valid samples only).
     Chance-controlled response  D = d(event) - mean d(its controls).
  4. Primary models (respiratory events): D ~ arousal + SpO2 drop + REM + supine + central + baseline fHR (centred within woman) + (1 | woman),
     REML random-intercept model written out in numpy (no statsmodels needed). Wald z p-values, Holm over the 4 tests
     (H1 arousal and H2 drop, each on dMean and dSD). 95% CI from the model and from a cluster bootstrap by woman
     (2000 resamples; variance ratio held at its REML estimate).
  5. Secondary: D per group with cluster-bootstrap CI, acceleration, time-resolved curves, event-level fHR-mHR coupling.
  NOT in this script: permutation negative control and the sensitivity analyses (next steps).

Usage:
    python3 msp_step4_analysis.py --root ~/msp --plan-file analysis_plan_2026-11-28.pdf
"""
import argparse
import csv
import datetime
import hashlib
import math
import os
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step1c import edf_start_tod  # noqa: E402
from msp_step2_qc import read_channel, valid  # noqa: E402
from msp_step3a_events import load_events  # noqa: E402

SEED = 2027
N_CTRL = 10
MIN_CTRL = 3
COV_MIN = 0.8
LAGS = np.arange(-40, 62, 2) if np is not None else None
GROUPS = ("A+/Hyp", "A+/NoHyp", "A-/Hyp", "A-/NoHyp", "spont/NoHyp")
SLEEP = {"SLEEP-S1", "SLEEP-S2", "SLEEP-S3", "SLEEP-REM"}
AROUS = ("AROUSAL", "AROUSAL-RESP", "AROUSAL-LM")
RESP = ("HYPOPNEA", "HYPOPNEA-CENTRAL", "APNEA-OBSTRUCTIVE", "APNEA-CENTRAL", "APNEA-MIXED")
POSITIONS = ("POSITION-SUPINE", "POSITION-LEFT", "POSITION-RIGHT", "POSITION-PRONE", "POSITION-UPRIGHT", "POSITION-UNKNOWN")

LOG = []


def out(s=""):
    print(s)
    LOG.append(s)


def section(t):
    out("\n" + "=" * 8 + " " + t + " " + "=" * 8)


# ------------------------------------------------------------------------------------------------ windows
def idx_range(lo, hi, a):
    return int(math.ceil((lo - a) / 2.0)), int(math.floor((hi - a) / 2.0))


def win_values(x, v, lo, hi, a):
    i0, i1 = idx_range(lo, hi, a)
    exp = max(i1 - i0 + 1, 1)
    j0, j1 = max(i0, 0), min(i1, len(x) - 1)
    if j1 < j0:
        return np.zeros(0), 0.0, np.zeros(0, bool)
    vv = v[j0:j1 + 1]
    return x[j0:j1 + 1][vv], float(vv.sum()) / exp, vv


def window_stats(f, vf, m, vm, a, t0, d, want_curve=True):
    """returns dict or None (coverage/size problems)"""
    B, covB, _ = win_values(f, vf, t0 - 40, t0 - 10, a)
    R, covR, vR = win_values(f, vf, t0, t0 + d + 30, a)
    if covB < COV_MIN or covR < COV_MIN or len(B) < 3 or len(R) < 3:
        return None
    mB = float(B.mean())
    res = {"mean_B": mB, "d_mean": float(R.mean()) - mB, "d_sd": float(R.std(ddof=1)) - float(B.std(ddof=1))}
    # acceleration / deceleration: >= 8 consecutive valid samples (16 s) beyond median(B) +- 15 bpm
    i0, _ = idx_range(t0, t0 + d + 30, a)
    j0 = max(i0, 0)
    seg = f[j0:j0 + len(vR)]
    medB = float(np.median(B))
    for name, cond in (("acc", vR & (seg >= medB + 15)), ("dec", vR & (seg <= medB - 15))):
        run = best = 0
        for c in cond:
            run = run + 1 if c else 0
            best = max(best, run)
        res[name] = int(best >= 8)
    Bm, _, _ = win_values(m, vm, t0 - 40, t0 - 10, a)
    Rm, _, _ = win_values(m, vm, t0, t0 + d + 30, a)
    res["d_mhr"] = float(Rm.mean() - Bm.mean()) if (len(Bm) >= 3 and len(Rm) >= 3) else float("nan")
    if want_curve:
        ii = np.rint((t0 + LAGS - a) / 2.0).astype(int)
        ok = (ii >= 0) & (ii < len(f))
        cur = np.full(len(LAGS), np.nan)
        good = ok.copy()
        good[ok] = vf[ii[ok]]
        cur[good] = f[ii[good]] - mB
        res["curve"] = cur
    return res


# ------------------------------------------------------------------------------------------------ models
def reml_fit(y, X, g):
    """random-intercept LMM by REML. returns beta, cov(beta), sigma_u, sigma_e, lambda, per-group stats"""
    gs = np.unique(g)
    idx = [np.flatnonzero(g == u) for u in gs]
    N, p = X.shape
    A = np.stack([X[i].T @ X[i] for i in idx])
    s = np.stack([X[i].sum(0) for i in idx])
    b = np.stack([X[i].T @ y[i] for i in idx])
    sy = np.array([y[i].sum() for i in idx])
    yy = np.array([y[i] @ y[i] for i in idx])
    n = np.array([len(i) for i in idx], float)

    def crit(lam):
        c = lam / (1 + n * lam)
        XtVX = (A - c[:, None, None] * (s[:, :, None] * s[:, None, :])).sum(0)
        XtVy = (b - c[:, None] * s * sy[:, None]).sum(0)
        yVy = (yy - c * sy * sy).sum()
        beta = np.linalg.solve(XtVX, XtVy)
        rss = max(yVy - XtVy @ beta, 1e-12)
        s2 = rss / (N - p)
        _, ld = np.linalg.slogdet(XtVX)
        return (N - p) * math.log(s2) + float(np.log(1 + n * lam).sum()) + ld, beta, s2, XtVX

    grid = np.r_[0.0, np.logspace(-4, 2, 61)]
    vals = [crit(l)[0] for l in grid]
    k = int(np.argmin(vals))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    for _ in range(40):  # golden-section refinement
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if crit(m1)[0] < crit(m2)[0]:
            hi = m2
        else:
            lo = m1
    lam = 0.5 * (lo + hi)
    if crit(lam)[0] > vals[k]:
        lam = grid[k]
    _, beta, s2, XtVX = crit(lam)
    cov = s2 * np.linalg.inv(XtVX)
    pack = (A, s, b, sy, n, lam)
    return beta, cov, math.sqrt(lam * s2), math.sqrt(s2), lam, pack


def boot_beta(pack, rng, nboot=2000):
    A, s, b, sy, n, lam = pack
    G, p = len(n), A.shape[1]
    c = lam / (1 + n * lam)
    M = A - c[:, None, None] * (s[:, :, None] * s[:, None, :])
    v = b - c[:, None] * s * sy[:, None]
    betas = np.zeros((nboot, p))
    for k in range(nboot):
        w = rng.multinomial(G, np.ones(G) / G).astype(float)
        betas[k] = np.linalg.solve(np.tensordot(w, M, axes=1), w @ v)
    return betas


def norm_p(z):
    return math.erfc(abs(z) / math.sqrt(2))


def holm(ps):
    order = np.argsort(ps)
    adj = np.zeros(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(run, 1.0)
    return adj


def group_mean_ci(vals, women, rng, nboot=2000):
    """event-weighted mean with a cluster bootstrap by woman"""
    vals = np.asarray(vals, float)
    ok = np.isfinite(vals)
    vals, women = vals[ok], np.asarray(women)[ok]
    if len(vals) < 5:
        return float("nan"), float("nan"), float("nan")
    ws = np.unique(women)
    sums = np.array([vals[women == w].sum() for w in ws])
    cnts = np.array([(women == w).sum() for w in ws], float)
    bs = []
    for _ in range(nboot):
        w = rng.multinomial(len(ws), np.ones(len(ws)) / len(ws))
        bs.append((w @ sums) / max(w @ cnts, 1))
    return float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--plan-file", required=False, help="your saved, dated copy of the analysis plan (PDF, docx or text)")
    ap.add_argument("--nboot", type=int, default=2000)
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    if not a_.plan_file or not os.path.isfile(a_.plan_file):
        sys.exit("STOP: pass --plan-file <saved copy of the analysis plan>. The plan must be saved (with a date) BEFORE "
                 "any fHR response is computed. Export the doc as PDF, store it (ideally in git), then rerun.")
    size = os.path.getsize(a_.plan_file)
    if size < 2000:
        sys.exit(f"STOP: the plan file is only {size} bytes (the real plan is about 15,000). It is empty or truncated; "
                 "save the complete plan first.")
    h = hashlib.sha256(open(a_.plan_file, "rb").read()).hexdigest()
    out(f"run started {datetime.datetime.now().isoformat(timespec='seconds')}")
    out(f"plan file: {a_.plan_file} ({size} bytes)\n  sha256: {h}\n  modified: "
        f"{datetime.datetime.fromtimestamp(os.path.getmtime(a_.plan_file)).isoformat(timespec='seconds')}")
    out(f"seed {SEED}; {N_CTRL} controls max; min {MIN_CTRL}; coverage >= {COV_MIN:.0%}; bootstrap {a_.nboot}")

    d_psg = os.path.join(a_.root, "original", "PSG")
    ev_rows = list(csv.DictReader(open(os.path.join(a_.out, "step3c_final_events.csv"))))
    ev_rows = [r for r in ev_rows if r["group"] in GROUPS]
    axis = {}
    p_axis = os.path.join(a_.out, "step2c_axis_check.csv")
    if os.path.exists(p_axis):
        for r in csv.DictReader(open(p_axis)):
            try:
                axis[r["id"]] = (int(r["a_scale2"]), float(r["r_scale2"]))
            except (ValueError, KeyError):
                pass
    good = sorted(a for a, r in axis.values() if r >= 0.5)
    a_def = int(round(good[len(good) // 2])) if good else 2
    by_w = defaultdict(list)
    for r in ev_rows:
        by_w[r["id"]].append(r)
    out(f"{len(ev_rows)} events in {len(by_w)} women entering the analysis (before the control rule)")

    results, curves_store, dropped = [], [], Counter()
    t_start = time.time()
    for k, (w, evs) in enumerate(sorted(by_w.items()), 1):
        sid = "msp-" + w
        p = os.path.join(d_psg, sid + ".edf")
        hd = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(hd["signals"])}
        a, r_ = axis.get(w, (a_def, 0.0))
        if r_ < 0.5:
            a = a_def
        f, m = read_channel(p, hd, idx["FHR2"]), read_channel(p, hd, idx["MHR2"])
        vf, vm = valid(f), valid(m)
        st = edf_start_tod(hd)
        ev = load_events(os.path.join(d_psg, sid + ".csv"), st)
        dur_s = hd["duration_h"] * 3600

        eps = sorted((s, t) for t in SLEEP for (s, _, _) in ev.get(t, []))
        ep_s, ep_t = [e[0] for e in eps], [e[1] for e in eps]
        pos = sorted((s, t) for t in POSITIONS for (s, _, _) in ev.get(t, []))
        pos_s, pos_t = [x[0] for x in pos], [x[1] for x in pos]
        import bisect

        def stage_at(t):
            j = bisect.bisect_right(ep_s, t) - 1
            return ep_t[j] if j >= 0 and t < ep_s[j] + 31 else None

        def pos_at(t):
            j = bisect.bisect_right(pos_s, t) - 1
            return pos_t[j] if j >= 0 else "POSITION-UNKNOWN"

        bad = np.zeros(int(dur_s) + 300, bool)

        def mark(lo, hi):
            bad[max(int(lo), 0):max(int(hi), 0) + 1] = True

        for t in RESP + AROUS:
            for (s0, e0, _) in ev.get(t, []):
                mark(s0 - 90, e0 + 60)
        for (s0, e0, loc) in ev.get("SIGNAL-ARTIFACT", []):
            if loc.startswith(("SpO2", "Resp.")):
                mark(s0 - 90, e0 + 60)
        for t in ("HR_Lag", "HR_Resampled_Lag"):
            for (s0, e0, _) in ev.get(t, []):
                mark(s0 - 90, e0 + 60)
        for (s0, _, _) in ev.get("DESAT", []):
            mark(s0 - 90, s0 + 60)
        for s0 in pos_s:
            mark(s0 - 90, s0 + 60)
        pool = defaultdict(list)
        for s0 in ep_s:
            if 60 < s0 < dur_s - 100 and not bad[int(s0)]:
                stg = stage_at(s0)
                pool[("REM" if stg == "SLEEP-REM" else "NREM", "supine" if pos_at(s0) == "POSITION-SUPINE" else "other")].append(s0)
        # coverage on the candidate grid [t-40, t+60] as in step 3a
        for key in list(pool):
            keep = []
            for t in pool[key]:
                _, c1, _ = win_values(f, vf, t - 40, t + 60, a)
                if c1 >= COV_MIN:
                    keep.append(t)
            pool[key] = keep
        rng = np.random.default_rng([SEED, int("".join(ch for ch in w if ch.isdigit()) or 0)])
        for e in sorted(evs, key=lambda r: (r["kind"], float(r["start_s"]))):
            t0, d = float(e["start_s"]), float(e["dur_s"])
            ws = window_stats(f, vf, m, vm, a, t0, d)
            if ws is None:
                dropped["event windows fail coverage on recheck"] += 1
                continue
            key = ("REM" if e["stage"] == "SLEEP-REM" else "NREM", "supine" if e["pos"] == "POSITION-SUPINE" else "other")
            cand = pool.get(key, [])
            draw = [cand[i] for i in rng.permutation(len(cand))[:N_CTRL]] if cand else []
            cs = [x for x in (window_stats(f, vf, m, vm, a, t, d) for t in draw) if x is not None]
            if len(cs) < MIN_CTRL:
                dropped["fewer than 3 usable controls"] += 1
                continue
            row = {"id": w, "group": e["group"], "kind": e["kind"], "type": e["type"], "stage": e["stage"], "pos": e["pos"],
                   "arousal": 1 if e["group"].startswith("A+") else 0, "drop": float(e["drop"]) if e["drop"] != "" else float("nan"),
                   "rem": int(e["stage"] == "SLEEP-REM"), "supine": int(e["pos"] == "POSITION-SUPINE"),
                   "central": int("CENTRAL" in e["type"]), "base": ws["mean_B"], "n_ctrl": len(cs),
                   "D_mean": ws["d_mean"] - float(np.mean([c["d_mean"] for c in cs])),
                   "D_sd": ws["d_sd"] - float(np.mean([c["d_sd"] for c in cs])),
                   "D_acc": ws["acc"] - float(np.mean([c["acc"] for c in cs])),
                   "D_dec": ws["dec"] - float(np.mean([c["dec"] for c in cs])),
                   "D_mhr": ws["d_mhr"] - float(np.nanmean([c["d_mhr"] for c in cs])) if np.isfinite(ws["d_mhr"]) and np.isfinite([c["d_mhr"] for c in cs]).any() else float("nan")}
            with np.errstate(all="ignore"):
                cc = np.nanmean(np.stack([c["curve"] for c in cs]), axis=0)
            curves_store.append((w, e["group"], ws["curve"] - cc))
            results.append(row)
        if k % 10 == 0:
            out(f"  ... {k}/{len(by_w)} women ({time.time() - t_start:.0f}s)")

    section("1. What survived")
    out(f"  events analysed: {len(results)} in {len({r['id'] for r in results})} women; dropped: {dict(dropped)}")
    for g in GROUPS:
        rr = [r for r in results if r["group"] == g]
        out(f"    {g:12s} {len(rr):5d} events, {len({r['id'] for r in rr}):3d} women, median controls "
            f"{np.median([r['n_ctrl'] for r in rr]) if rr else float('nan'):.0f}")

    fp = os.path.join(a_.out, "step4_event_outcomes.csv")
    keys = ["id", "group", "kind", "type", "stage", "pos", "arousal", "drop", "rem", "supine", "central", "base", "n_ctrl",
            "D_mean", "D_sd", "D_acc", "D_dec", "D_mhr"]
    with open(fp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(results)

    # ---------------------------------------------------------------- primary
    section("2. PRIMARY: chance-controlled response of respiratory events (random-intercept model, REML)")
    R = [r for r in results if r["kind"] == "resp" and np.isfinite(r["drop"])]
    wmean = {w: float(np.mean([r["base"] for r in R if r["id"] == w])) for w in {r["id"] for r in R}}
    Xfull = np.array([[1, r["arousal"], r["drop"], r["rem"], r["supine"], r["central"], r["base"] - wmean[r["id"]]] for r in R], float)
    gid = np.array([r["id"] for r in R])
    names_full = ["intercept", "arousal (A+ vs A-)", "SpO2 drop (per pp)", "REM", "supine", "central type",
                  "baseline fHR, within woman (per bpm)"]
    keep_cols = [0] + [j for j in range(1, Xfull.shape[1]) if Xfull[:, j].std() > 0]
    omitted = [names_full[j] for j in range(Xfull.shape[1]) if j not in keep_cols]
    if omitted:
        out(f"  terms omitted because they do not vary in this data: {omitted}")
    X = Xfull[:, keep_cols]
    names = [names_full[j] for j in keep_cols]
    J1, J2 = names.index("arousal (A+ vs A-)"), names.index("SpO2 drop (per pp)")
    rng = np.random.default_rng(SEED)
    primary = {}
    ps, labels = [], []
    for outc, lab in (("D_mean", "dMean fHR (bpm)"), ("D_sd", "dSD fHR (bpm)")):
        y = np.array([r[outc] for r in R], float)
        beta, cov, su, se_, lam, pack = reml_fit(y, X, gid)
        bs = boot_beta(pack, rng, a_.nboot)
        se = np.sqrt(np.diag(cov))
        z = beta / se
        p = np.array([norm_p(x) for x in z])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        primary[outc] = (beta, se, p, lo, hi)
        out(f"\n  Outcome {lab}: {len(y)} events, {len(set(gid))} women; sigma_woman {su:.2f}, sigma_residual {se_:.2f}, "
            f"ICC {su ** 2 / (su ** 2 + se_ ** 2):.2f}")
        out(f"    {'term':24s} {'estimate':>9s} {'SE':>6s} {'model 95% CI':>20s} {'bootstrap 95% CI':>20s} {'p (Wald z)':>11s}")
        for i, nm in enumerate(names):
            out(f"    {nm:24s} {beta[i]:+9.2f} {se[i]:6.2f} [{beta[i] - 1.96 * se[i]:+7.2f},{beta[i] + 1.96 * se[i]:+7.2f}] "
                f"[{lo[i]:+7.2f},{hi[i]:+7.2f}] {p[i]:11.4f}")
        ps += [p[J1], p[J2]]
        labels += [f"H1 arousal / {lab}", f"H2 SpO2 drop / {lab}"]
    adj = holm(np.array(ps))
    out("\n  Holm-adjusted primary tests (family-wise alpha 0.05):")
    for lab, pr, ad in zip(labels, ps, adj):
        outc = "D_mean" if "dMean" in lab else "D_sd"
        j = J1 if lab.startswith("H1") else J2
        beta, se, p, lo, hi = primary[outc]
        disagree = (lo[j] > 0 or hi[j] < 0) != (pr < 0.05)
        out(f"    {lab:42s} estimate {beta[j]:+6.2f}  p {pr:.4f}  Holm {ad:.4f}  "
            f"{'SIGNIFICANT' if ad < 0.05 else 'not significant'}"
            f"{'   <-- model and bootstrap CI disagree: per plan the bootstrap CI is reported' if disagree else ''}")

    # ---------------------------------------------------------------- secondary
    section("3. Secondary: chance-controlled response by group (mean D with 95% cluster-bootstrap CI)")
    out(f"  {'group':12s} {'n':>5s} {'women':>6s} | {'dMean (bpm)':>24s} | {'dSD (bpm)':>24s} | {'acceleration (diff in prob.)':>30s}")
    for g in GROUPS:
        rr = [r for r in results if r["group"] == g]
        if not rr:
            continue
        wn = [r["id"] for r in rr]
        cells = []
        for k_ in ("D_mean", "D_sd", "D_acc"):
            m_, lo_, hi_ = group_mean_ci([r[k_] for r in rr], wn, rng, a_.nboot)
            cells.append(f"{m_:+6.2f} [{lo_:+6.2f},{hi_:+6.2f}]")
        out(f"  {g:12s} {len(rr):5d} {len(set(wn)):6d} | {cells[0]:>24s} | {cells[1]:>24s} | {cells[2]:>30s}")
    out("  (A-/NoHyp is exploratory; A+/Hyp has few women with >= 3 events)")

    section("4. Secondary: time-resolved fHR change, event minus matched controls (bpm; mean of women means)")
    out(f"  {'lag (s)':>8s} " + " ".join(f"{g:>13s}" for g in GROUPS))
    table = {}
    for g in GROUPS:
        per_w = defaultdict(list)
        for w, grp, cur in curves_store:
            if grp == g:
                per_w[w].append(cur)
        with np.errstate(all="ignore"):
            wm = [np.nanmean(np.stack(c), axis=0) for c in per_w.values() if len(c) >= 2]
        table[g] = np.nanmean(np.stack(wm), axis=0) if wm else np.full(len(LAGS), np.nan)
    for j, L in enumerate(LAGS):
        if L % 4 == 0:
            out(f"  {L:8d} " + " ".join(f"{table[g][j]:+13.2f}" for g in GROUPS))

    section("5. Secondary: event-level coupling, change in mHR vs change in fHR (both minus controls)")
    rr = [r for r in results if r["kind"] == "resp" and np.isfinite(r["D_mhr"])]
    if len(rr) > 20:
        wn = np.array([r["id"] for r in rr])
        xs = np.array([r["D_mhr"] for r in rr])
        ys = np.array([r["D_mean"] for r in rr])
        for w in np.unique(wn):
            xs[wn == w] -= xs[wn == w].mean()
            ys[wn == w] -= ys[wn == w].mean()
        r0 = float(np.corrcoef(xs, ys)[0, 1])
        ws_ = np.unique(wn)
        ix = [np.flatnonzero(wn == w) for w in ws_]
        bs = []
        for _ in range(1000):
            pick = rng.integers(0, len(ws_), len(ws_))
            sel = np.concatenate([ix[i] for i in pick])
            bs.append(float(np.corrcoef(xs[sel], ys[sel])[0, 1]))
        out(f"  within-woman correlation of dMean(mHR) and dMean(fHR): r = {r0:+.3f} "
            f"(95% bootstrap CI {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f}), {len(rr)} events")
    else:
        out("  too few events")

    section("6. Run record")
    out(f"  per-event table: {fp}")
    lp = os.path.join(a_.out, "step4_results_log.txt")
    with open(lp, "w") as fh:
        fh.write("\n".join(LOG))
    out(f"  log with plan hash: {lp}")
    out("  Next: permutation negative control and the pre-specified sensitivity analyses.")


if __name__ == "__main__":
    main()
