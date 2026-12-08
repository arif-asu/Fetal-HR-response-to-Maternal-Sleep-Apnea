#!/usr/bin/env python3
"""
MSP step 5: permutation negative control + robustness analyses for the Step 4 primary results
(needs msp_step4_analysis.py and the other scripts in the same folder; reads the step2c / step3c outputs)

Part A  re-runs the BASELINE analysis with its own code path and must reproduce the Step 4 numbers
        (a built-in check that this script has not drifted from the frozen pipeline).
Part B  sensitivity analyses from the plan that need only Step 4 inputs:
          no central events (#3) | alignment offset -2 s / +2 s (#5) | coverage 90% (#6)
          align A+ events on the arousal onset (#8) | linear interpolation of single missing samples (#9)
          leave one woman out and equal weight per woman (#10) | hypoxia threshold 2 and 4 pp (#7, group means)
        Plan items #1 (add NSRR-flagged women), #2 (relaxed isolation), #4 (ambiguous desaturation) and the 70% coverage
        arm of #6 change the event list itself and need steps 3a/3c to be re-run: later.
        One extra check is added AFTER seeing the primary results and is labelled POST HOC: matching controls on three
        stage groups (REM / N3 / N1-N2) instead of two (REM / NREM).
Part C  permutation negative control: in every woman the fHR and mHR series are shifted circularly by a random 10-30 minutes
        (either direction) while all annotations stay in place; the whole pipeline (controls included) is rerun.
        This gives the distribution of every statistic when fHR has no link to the events.

Usage:
    python3 msp_step5_robustness.py --root ~/msp --nperm 500
    (add --skip-perm to run only A and B; about 20-30 minutes for 500 permutations on a workstation)
"""
import argparse
import bisect
import csv
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step1c import edf_start_tod  # noqa: E402
from msp_step2_qc import read_channel, valid  # noqa: E402
from msp_step3a_events import load_events  # noqa: E402
from msp_step4_analysis import (AROUS, GROUPS, MIN_CTRL, N_CTRL, POSITIONS, RESP, SEED, SLEEP,  # noqa: E402
                                group_mean_ci, holm, idx_range, norm_p, reml_fit, win_values)

import math  # noqa: E402


def section(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8, flush=True)


# ------------------------------------------------------------------------------ windows (same maths as step 4)
def wstats(f, vf, a, t0, d, cov_min):
    B, covB, _ = win_values(f, vf, t0 - 40, t0 - 10, a)
    R, covR, _ = win_values(f, vf, t0, t0 + d + 30, a)
    if covB < cov_min or covR < cov_min or len(B) < 3 or len(R) < 3:
        return None
    mB = float(B.mean())
    return {"mean_B": mB, "d_mean": float(R.mean()) - mB, "d_sd": float(R.std(ddof=1)) - float(B.std(ddof=1))}


def fill_single(f):
    ok = valid(f)
    inv = ~ok
    cond = inv[1:-1] & ~inv[:-2] & ~inv[2:]
    g = f.copy()
    g[1:-1][cond] = (f[:-2][cond] + f[2:][cond]) / 2.0
    return g


# ------------------------------------------------------------------------------ preparation (once)
def prepare(root, out_dir):
    d_psg = os.path.join(root, "original", "PSG")
    rows = [r for r in csv.DictReader(open(os.path.join(out_dir, "step3c_final_events.csv"))) if r["group"] in GROUPS]
    axis = {}
    p_axis = os.path.join(out_dir, "step2c_axis_check.csv")
    if os.path.exists(p_axis):
        for r in csv.DictReader(open(p_axis)):
            try:
                axis[r["id"]] = (int(r["a_scale2"]), float(r["r_scale2"]))
            except (ValueError, KeyError):
                pass
    good = sorted(a for a, r in axis.values() if r >= 0.5)
    a_def = int(round(good[len(good) // 2])) if good else 2
    by_w = defaultdict(list)
    for r in rows:
        by_w[r["id"]].append(r)
    prep = {}
    for w, evs in sorted(by_w.items()):
        sid = "msp-" + w
        hd = read_edf_header(os.path.join(d_psg, sid + ".edf"))
        idx = {s["label"]: i for i, s in enumerate(hd["signals"])}
        a, r_ = axis.get(w, (a_def, 0.0))
        if r_ < 0.5:
            a = a_def
        f = read_channel(os.path.join(d_psg, sid + ".edf"), hd, idx["FHR2"])
        ev = load_events(os.path.join(d_psg, sid + ".csv"), edf_start_tod(hd))
        dur_s = hd["duration_h"] * 3600
        eps = sorted((s, t) for t in SLEEP for (s, _, _) in ev.get(t, []))
        pos = sorted((s, t) for t in POSITIONS for (s, _, _) in ev.get(t, []))
        bad = np.zeros(int(dur_s) + 300, bool)

        def mark(lo, hi, bad=bad):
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
        for s0, _ in pos:
            mark(s0 - 90, s0 + 60)
        prep[w] = {"f": f, "a": a, "dur_s": dur_s, "ep_s": [e[0] for e in eps], "ep_t": [e[1] for e in eps],
                   "pos_s": [x[0] for x in pos], "pos_t": [x[1] for x in pos], "bad": bad, "events": evs,
                   "arousals": sorted((s, e) for t in AROUS for (s, e, _) in ev.get(t, []))}
    return prep, a_def


def stage_group(stage, mode):
    if stage == "SLEEP-REM":
        return "REM"
    if mode == 3 and stage == "SLEEP-S3":
        return "N3"
    return "NREM" if mode == 2 else "N12"


# ------------------------------------------------------------------------------ one full pass of the pipeline
def run_pipeline(prep, cfg, roll_rng=None):
    cov_min = cfg.get("cov_min", 0.8)
    res = []
    for w, P in prep.items():
        f = P["f"]
        if roll_rng is not None:
            k = int(roll_rng.integers(300, 901)) * (1 if roll_rng.random() < 0.5 else -1)  # 10-30 min at 0.5 Hz
            f = np.roll(f, k)
        if cfg.get("interp"):
            f = fill_single(f)
        vf = valid(f)
        a = P["a"] + cfg.get("a_shift", 0)
        mode = cfg.get("stage_mode", 2)
        ep_s, ep_t, pos_s, pos_t = P["ep_s"], P["ep_t"], P["pos_s"], P["pos_t"]

        def stage_at(t):
            j = bisect.bisect_right(ep_s, t) - 1
            return ep_t[j] if j >= 0 and t < ep_s[j] + 31 else None

        def pos_at(t):
            j = bisect.bisect_right(pos_s, t) - 1
            return pos_t[j] if j >= 0 else "POSITION-UNKNOWN"

        pool = defaultdict(list)
        for s0 in ep_s:
            if 60 < s0 < P["dur_s"] - 100 and not P["bad"][int(s0)]:
                stg = stage_at(s0)
                pool[(stage_group(stg, mode), "supine" if pos_at(s0) == "POSITION-SUPINE" else "other")].append(s0)
        for key in list(pool):
            pool[key] = [t for t in pool[key] if win_values(f, vf, t - 40, t + 60, a)[1] >= cov_min]
        rng = np.random.default_rng([SEED, int("".join(ch for ch in w if ch.isdigit()) or 0)])
        for e in sorted(P["events"], key=lambda r: (r["kind"], float(r["start_s"]))):
            if cfg.get("no_central") and "CENTRAL" in e["type"]:
                continue
            t0, d = float(e["start_s"]), float(e["dur_s"])
            if cfg.get("align_arousal") and e["group"].startswith("A+"):
                cand_a = [(s, en) for (s, en) in P["arousals"] if t0 <= s <= t0 + d + 15]
                if cand_a:
                    t0, d = cand_a[0][0], max(cand_a[0][1] - cand_a[0][0], 0.0)
            ws = wstats(f, vf, a, t0, d, cov_min)
            if ws is None:
                continue
            key = (stage_group(e["stage"], mode), "supine" if e["pos"] == "POSITION-SUPINE" else "other")
            cand = pool.get(key, [])
            draw = [cand[i] for i in rng.permutation(len(cand))[:N_CTRL]] if cand else []
            cs = [x for x in (wstats(f, vf, a, t, d, cov_min) for t in draw) if x is not None]
            if len(cs) < MIN_CTRL:
                continue
            j_ = bisect.bisect_left(pos_s, t0 - 30)
            pos_near = int(j_ < len(pos_s) and pos_s[j_] <= t0 + d + 60)
            cm, csd = float(np.mean([c["d_mean"] for c in cs])), float(np.mean([c["d_sd"] for c in cs]))
            res.append({"id": w, "group": e["group"], "kind": e["kind"], "arousal": int(e["group"].startswith("A+")),
                        "drop": float(e["drop"]) if e["drop"] != "" else float("nan"),
                        "rem": int(e["stage"] == "SLEEP-REM"), "supine": int(e["pos"] == "POSITION-SUPINE"),
                        "central": int("CENTRAL" in e["type"]), "base": ws["mean_B"],
                        "D_mean": ws["d_mean"] - cm, "D_sd": ws["d_sd"] - csd,
                        # extra fields for step 5b (descriptive checks); they do not change any estimate
                        "raw_mean": ws["d_mean"], "raw_sd": ws["d_sd"], "ctrl_mean": cm, "ctrl_sd": csd,
                        "dur": d, "pos_near": pos_near})
    return res


# ------------------------------------------------------------------------------ models
def design(R):
    wmean = {w: float(np.mean([r["base"] for r in R if r["id"] == w])) for w in {r["id"] for r in R}}
    Xf = np.array([[1, r["arousal"], r["drop"], r["rem"], r["supine"], r["central"], r["base"] - wmean[r["id"]]] for r in R], float)
    keep = [0] + [j for j in range(1, Xf.shape[1]) if Xf[:, j].std() > 0]
    X = Xf[:, keep]
    return X, keep.index(1), keep.index(2), np.array([r["id"] for r in R])


def fit_primary(res):
    R = [r for r in res if r["kind"] == "resp" and np.isfinite(r["drop"])]
    if len(R) < 30:
        return None
    X, J1, J2, gid = design(R)
    out = {"n": len(R), "G": len(set(gid))}
    for o in ("D_mean", "D_sd"):
        y = np.array([r[o] for r in R], float)
        beta, cov, *_ = reml_fit(y, X, gid)
        se = np.sqrt(np.diag(cov))
        out[o] = {"ar": (beta[J1], se[J1]), "dr": (beta[J2], se[J2])}
    return out


def group_means(res):
    out = {}
    for g in GROUPS:
        v = [r for r in res if r["group"] == g]
        out[g] = (float(np.mean([r["D_mean"] for r in v])), float(np.mean([r["D_sd"] for r in v]))) if v else (float("nan"),) * 2
    return out


def wls_cluster(y, X, g):
    gs = np.unique(g)
    n_g = {u: (g == u).sum() for u in gs}
    w = np.array([1.0 / n_g[u] for u in g])
    XtWX = (X * w[:, None]).T @ X
    beta = np.linalg.solve(XtWX, (X * w[:, None]).T @ y)
    r = y - X @ beta
    meat = np.zeros_like(XtWX)
    for u in gs:
        ix = g == u
        s = (X[ix] * w[ix, None]).T @ r[ix]
        meat += np.outer(s, s)
    N, p, G = len(y), X.shape[1], len(gs)
    inv = np.linalg.inv(XtWX)
    V = inv @ meat @ inv * (G / (G - 1)) * ((N - 1) / (N - p))
    return beta, np.sqrt(np.diag(V))


def fmt(est):
    return f"{est[0]:+5.2f} [{est[0] - 1.96 * est[1]:+5.2f},{est[0] + 1.96 * est[1]:+5.2f}]"


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    ap.add_argument("--nperm", type=int, default=500)
    ap.add_argument("--skip-perm", action="store_true")
    ap.add_argument("--skip-sens", action="store_true")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    t_all = time.time()
    prep, a_def = prepare(a_.root, a_.out)
    print(f"{len(prep)} women prepared; default alignment offset {a_def} s", flush=True)

    # ---------------------------------------------------------------- A
    section("A. Baseline analysis through this script (must equal Step 4)")
    base = run_pipeline(prep, {})
    bp = fit_primary(base)
    print(f"  {bp['n']} respiratory events, {bp['G']} women")
    print(f"  dMean: arousal {fmt(bp['D_mean']['ar'])}   SpO2 drop {fmt(bp['D_mean']['dr'])}")
    print(f"  dSD  : arousal {fmt(bp['D_sd']['ar'])}   SpO2 drop {fmt(bp['D_sd']['dr'])}")
    print("  Step 4 gave: dMean arousal +0.16 / drop +0.17; dSD arousal +1.10 / drop -0.07. If they differ, stop and tell me.")

    # ---------------------------------------------------------------- B
    if not a_.skip_sens:
        section("B. Sensitivity analyses (estimate [95% CI from the model]; dMean in bpm, dSD in bpm)")
        print(f"  {'analysis':44s} {'events':>6s} {'women':>5s} | {'dMean arousal':>20s} {'dMean drop/pp':>20s} | {'dSD arousal':>20s} {'dSD drop/pp':>20s}")
        configs = [("baseline (plan)", {}, False),
                   ("#3 exclude central events", {"no_central": True}, False),
                   ("#5 alignment offset -2 s", {"a_shift": -2}, False),
                   ("#5 alignment offset +2 s", {"a_shift": 2}, False),
                   ("#6 coverage threshold 90%", {"cov_min": 0.9}, False),
                   ("#8 A+ aligned on arousal onset", {"align_arousal": True}, False),
                   ("#9 interpolate single missing samples", {"interp": True}, False),
                   ("POST HOC: 3 stage groups for matching", {"stage_mode": 3}, True)]
        for name, cfg, posthoc in configs:
            res = base if not cfg else run_pipeline(prep, cfg)
            fp = fit_primary(res)
            if fp is None:
                print(f"  {name:44s} too few events")
                continue
            print(f"  {name:44s} {fp['n']:6d} {fp['G']:5d} | {fmt(fp['D_mean']['ar']):>20s} {fmt(fp['D_mean']['dr']):>20s} | "
                  f"{fmt(fp['D_sd']['ar']):>20s} {fmt(fp['D_sd']['dr']):>20s}", flush=True)
        print("  (the POST HOC row was added after the primary results were seen and is not part of the frozen plan)")

        R = [r for r in base if r["kind"] == "resp" and np.isfinite(r["drop"])]
        X, J1, J2, gid = design(R)
        # leave one woman out
        lo = {o: {"ar": [], "dr": []} for o in ("D_mean", "D_sd")}
        for w in sorted(set(gid)):
            keep = gid != w
            for o in lo:
                y = np.array([r[o] for r in R], float)
                beta, *_ = reml_fit(y[keep], X[keep], gid[keep])
                lo[o]["ar"].append(beta[J1])
                lo[o]["dr"].append(beta[J2])
        print("\n  #10 leave one woman out (range of the estimate over all refits):")
        for o, lab in (("D_mean", "dMean"), ("D_sd", "dSD")):
            print(f"      {lab}: arousal {min(lo[o]['ar']):+.2f} to {max(lo[o]['ar']):+.2f}   SpO2 drop {min(lo[o]['dr']):+.3f} to {max(lo[o]['dr']):+.3f}")
        # equal weight per woman
        print("  #10 each woman weighted equally (weighted least squares, cluster-robust SE):")
        for o, lab in (("D_mean", "dMean"), ("D_sd", "dSD")):
            y = np.array([r[o] for r in R], float)
            beta, se = wls_cluster(y, X, gid)
            print(f"      {lab}: arousal {fmt((beta[J1], se[J1]))}   SpO2 drop {fmt((beta[J2], se[J2]))}")
        # hypoxia threshold in group means
        print("  #7 chance-controlled dMean / dSD by arousal x hypoxia threshold (respiratory events; mean [95% bootstrap CI]):")
        rng = np.random.default_rng(SEED)
        for thr in (2.0, 3.0, 4.0):
            for ar in (1, 0):
                for hyp in (True, False):
                    v = [r for r in R if r["arousal"] == ar and ((r["drop"] >= thr) == hyp)]
                    if len(v) < 20:
                        continue
                    wn = [r["id"] for r in v]
                    m1 = group_mean_ci([r["D_mean"] for r in v], wn, rng, 500)
                    m2 = group_mean_ci([r["D_sd"] for r in v], wn, rng, 500)
                    print(f"      threshold {thr:.0f} pp  A{'+' if ar else '-'}/{'Hyp  ' if hyp else 'NoHyp'} n={len(v):4d}  "
                          f"dMean {m1[0]:+5.2f} [{m1[1]:+5.2f},{m1[2]:+5.2f}]   dSD {m2[0]:+5.2f} [{m2[1]:+5.2f},{m2[2]:+5.2f}]")
        print("\n  Not run here (they change the event list; rerun steps 3a/3c first): #1 add NSRR-flagged women, "
              "#2 relaxed isolation, #4 ambiguous desaturation, #6 coverage 70%.")

    # ---------------------------------------------------------------- C
    if not a_.skip_perm:
        section(f"C. Permutation negative control: {a_.nperm} circular shifts of fHR (10-30 min) in every woman")
        obs = {"ar_mean": bp["D_mean"]["ar"][0], "dr_mean": bp["D_mean"]["dr"][0],
               "ar_sd": bp["D_sd"]["ar"][0], "dr_sd": bp["D_sd"]["dr"][0]}
        gm_obs = group_means(base)
        for g in GROUPS:
            obs[f"{g}|mean"], obs[f"{g}|sd"] = gm_obs[g]
        null = defaultdict(list)
        t_p = time.time()
        for b in range(a_.nperm):
            res = run_pipeline(prep, {}, roll_rng=np.random.default_rng([SEED, 9000 + b]))
            fp = fit_primary(res)
            if fp is None:
                continue
            null["ar_mean"].append(fp["D_mean"]["ar"][0])
            null["dr_mean"].append(fp["D_mean"]["dr"][0])
            null["ar_sd"].append(fp["D_sd"]["ar"][0])
            null["dr_sd"].append(fp["D_sd"]["dr"][0])
            gm = group_means(res)
            for g in GROUPS:
                null[f"{g}|mean"].append(gm[g][0])
                null[f"{g}|sd"].append(gm[g][1])
            if b == 0:
                print(f"  first permutation took {time.time() - t_p:.1f} s -> about {(time.time() - t_p) * a_.nperm / 60:.0f} min in total", flush=True)
            elif (b + 1) % 50 == 0:
                print(f"  ... {b + 1}/{a_.nperm} permutations ({(time.time() - t_p) / 60:.1f} min)", flush=True)
        print(f"\n  {'statistic':26s} {'observed':>9s} | {'null mean':>9s} {'null 2.5%':>9s} {'null 97.5%':>10s} | {'permutation p':>13s}")
        labels = [("ar_mean", "H1 arousal on dMean"), ("dr_mean", "H2 SpO2 drop on dMean"),
                  ("ar_sd", "H1 arousal on dSD"), ("dr_sd", "H2 SpO2 drop on dSD")] + \
                 [(f"{g}|mean", f"group {g} dMean") for g in GROUPS] + [(f"{g}|sd", f"group {g} dSD") for g in GROUPS]
        for key, lab in labels:
            v = np.array(null[key])
            if not len(v):
                continue
            p = (1 + np.sum(np.abs(v) >= abs(obs[key]))) / (1 + len(v))
            print(f"  {lab:26s} {obs[key]:+9.2f} | {v.mean():+9.2f} {np.percentile(v, 2.5):+9.2f} {np.percentile(v, 97.5):+10.2f} | {p:13.3f}")
        print("  permutation p = share of shifted runs with an estimate at least as extreme as the observed one (two-sided, +1 correction).")
        print("  Descriptive: the four primary rows are the same tests as in Step 4; Holm correction is NOT applied here.")
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
