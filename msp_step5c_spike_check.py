#!/usr/bin/env python3
"""
MSP step 5c: POST HOC check - is the fHR variability increase carried by a few extreme values (spikes) or by the whole distribution?
(needs msp_step5_robustness.py (patched version) and the other scripts in the same folder)

Why: around maternal arousals the chance-controlled change in the fHR standard deviation (dSD) is positive (+1.39 bpm for isolated
arousals), while the mean does not move. A standard deviation reacts strongly to a few extreme samples. Maternal movement can add
spikes to an abdominal fetal ECG without any change in the fetus. If the increase comes from a handful of extreme values, robust
measures of spread (which ignore them) will show little or nothing; if the whole distribution widens, they will show it too.

For every measure the same pipeline as in the plan is used (same events, same windows, same matched controls, change = response window
minus baseline window, chance-controlled by subtracting the matched-control change); only the measure of spread is replaced:
    SD                  the plan's measure
    robust SD           1.4826 x median absolute deviation (MAD)
    IQR                 interquartile range / 1.349
    SD without outliers SD after dropping samples further than 3 robust SDs from the window median
Output: chance-controlled change in each measure for the five groups, and the arousal / SpO2-drop coefficients of the primary model.
POST HOC: designed after the primary results were seen.

Usage:
    python3 msp_step5c_spike_check.py --root ~/msp
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np  # noqa: E402
from msp_step4_analysis import GROUPS, SEED, group_mean_ci, win_values  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402


def spread_sd(x):
    return float(x.std(ddof=1))


def spread_mad(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def spread_iqr(x):
    q75, q25 = np.percentile(x, [75, 25])
    return float((q75 - q25) / 1.349)


def spread_trim(x):
    med = float(np.median(x))
    s = spread_mad(x)
    keep = x[np.abs(x - med) <= 3 * s] if s > 0 else x
    return float(keep.std(ddof=1)) if len(keep) > 2 else float(x.std(ddof=1))


def make_wstats(spread):
    def wstats(f, vf, a, t0, d, cov_min):
        B, covB, _ = win_values(f, vf, t0 - 40, t0 - 10, a)
        R, covR, _ = win_values(f, vf, t0, t0 + d + 30, a)
        if covB < cov_min or covR < cov_min or len(B) < 3 or len(R) < 3:
            return None
        mB = float(B.mean())
        return {"mean_B": mB, "d_mean": float(R.mean()) - mB, "d_sd": spread(R) - spread(B)}
    return wstats


def fmt(c):
    return "   (too few)       " if c is None else f"{c[0]:+5.2f} [{c[1]:+5.2f},{c[2]:+5.2f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    prep, _ = S5.prepare(a_.root, a_.out)
    rng = np.random.default_rng(SEED)
    measures = [("SD (the plan's measure)", spread_sd), ("robust SD (1.4826 x MAD)", spread_mad),
                ("IQR / 1.349", spread_iqr), ("SD without outliers (> 3 robust SD)", spread_trim)]
    print("\n======== Chance-controlled change in the spread of fHR, by group (bpm; mean [95% cluster-bootstrap CI]) ========")
    print(f"  {'measure':38s} " + " ".join(f"{g:>19s}" for g in GROUPS))
    primary = []
    original = S5.wstats
    try:
        for name, spread in measures:
            S5.wstats = make_wstats(spread)
            res = S5.run_pipeline(prep, {})
            cells = []
            for g in GROUPS:
                rows = [r for r in res if r["group"] == g]
                cells.append(None if len(rows) < 20 else group_mean_ci([r["D_sd"] for r in rows], [r["id"] for r in rows], rng, 500))
            print(f"  {name:38s} " + " ".join(f"{fmt(c):>19s}" for c in cells), flush=True)
            primary.append((name, S5.fit_primary(res)))
    finally:
        S5.wstats = original
    print("\n======== Primary model (respiratory events) with each measure: arousal and SpO2-drop coefficients [95% CI from the model] ========")
    print(f"  {'measure':38s} {'arousal (A+ vs A-)':>22s} {'SpO2 drop per pp':>22s}")
    for name, fp in primary:
        if fp is None:
            continue
        print(f"  {name:38s} {S5.fmt(fp['D_sd']['ar']):>22s} {S5.fmt(fp['D_sd']['dr']):>22s}")
    print("\nHow to read it: if the robust rows are close to the SD row, the whole distribution widens around arousals;")
    print("if they are close to zero while the SD row is positive, the SD increase is carried by a few extreme values.")
    print("POST HOC. Done. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
