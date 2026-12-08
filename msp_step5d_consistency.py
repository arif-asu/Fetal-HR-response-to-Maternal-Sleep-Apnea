#!/usr/bin/env python3
"""
MSP step 5d: POST HOC - is the arousal-related fHR spread result carried by a few women, or is it consistent?
(needs msp_step5_robustness.py (patched), msp_step5c_spike_check.py and the other scripts in the same folder)

Asked for the groups with the dSD signal (isolated arousals "spont/NoHyp" and A+/NoHyp), for the plan's SD and for the robust SD:
  1. per-woman consistency: the mean chance-controlled change of each woman (women with >= 5 events), how many are positive, an exact sign test,
     the median of the women's means, and the equal-weight mean over women with a bootstrap CI
  2. concentration: share of the events contributed by the 5 largest contributors; the group mean after capping every woman at 10 events
  3. split-half replication: women are split at random into two halves (2000 times); the group mean is computed in each half;
     we report how often both halves are positive and how often both exceed +0.5 bpm

This does not make the result confirmatory (same data throughout). It shows whether it depends on a few women. POST HOC.

Usage:
    python3 msp_step5d_consistency.py --root ~/msp
"""
import argparse
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np  # noqa: E402
from msp_step4_analysis import SEED  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402
from msp_step5c_spike_check import make_wstats, spread_mad, spread_sd  # noqa: E402

GROUPS = ("spont/NoHyp", "A+/NoHyp")
MIN_EV = 5
NB = 2000


def sign_test(npos, nneg):
    n = npos + nneg
    if n == 0:
        return float("nan")
    k = max(npos, nneg)
    p = 2.0 * sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(p, 1.0)


def analyse(rows, rng):
    by_w = defaultdict(list)
    for r in rows:
        by_w[r["id"]].append(r["D_sd"])
    allm = float(np.mean([r["D_sd"] for r in rows]))
    big = {w: np.array(v) for w, v in by_w.items() if len(v) >= MIN_EV}
    means = {w: float(v.mean()) for w, v in big.items()}
    npos = sum(m > 0 for m in means.values())
    nneg = sum(m < 0 for m in means.values())
    vals = np.array(list(means.values()))
    bs = [float(np.mean(rng.choice(vals, len(vals)))) for _ in range(NB)]
    print(f"    all events: n={len(rows)} in {len(by_w)} women, event-weighted mean {allm:+.2f} bpm")
    print(f"    women with >= {MIN_EV} events: {len(means)}; positive {npos}, negative {nneg}; exact sign test p = {sign_test(npos, nneg):.4f}")
    print(f"    their means: median {np.median(vals):+.2f}, p10 {np.percentile(vals, 10):+.2f}, p90 {np.percentile(vals, 90):+.2f}; "
          f"equal-weight mean {vals.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
    sizes = sorted((len(v) for v in by_w.values()), reverse=True)
    share = 100.0 * sum(sizes[:5]) / len(rows)
    capped = []
    for w, v in by_w.items():
        v = np.array(v)
        capped += list(rng.permutation(v)[:10])
    print(f"    five largest contributors: {share:.0f}% of the events; group mean with at most 10 events per woman: {np.mean(capped):+.2f}")
    ws = np.array(sorted(by_w))
    idx = {w: np.array(by_w[w]) for w in ws}
    both_pos = both_half = 0
    halves = []
    for _ in range(NB):
        perm = rng.permutation(len(ws))
        a, b = ws[perm[: len(ws) // 2]], ws[perm[len(ws) // 2:]]
        ma = float(np.concatenate([idx[w] for w in a]).mean())
        mb = float(np.concatenate([idx[w] for w in b]).mean())
        halves += [ma, mb]
        both_pos += (ma > 0 and mb > 0)
        both_half += (ma > 0.5 and mb > 0.5)
    print(f"    split-half ({NB} random splits of the women): estimate per half median {np.median(halves):+.2f} "
          f"(2.5%-97.5%: {np.percentile(halves, 2.5):+.2f} to {np.percentile(halves, 97.5):+.2f}); "
          f"both halves positive in {100 * both_pos / NB:.0f}% of splits, both above +0.5 in {100 * both_half / NB:.0f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    prep, _ = S5.prepare(a_.root, a_.out)
    rng = np.random.default_rng(SEED)
    original = S5.wstats
    try:
        for name, spread in (("SD (the plan's measure)", spread_sd), ("robust SD (1.4826 x MAD)", spread_mad)):
            S5.wstats = make_wstats(spread)
            res = S5.run_pipeline(prep, {})
            print(f"\n======== {name} ========")
            for g in GROUPS:
                rows = [r for r in res if r["group"] == g]
                print(f"\n  group {g}")
                if len(rows) < 20:
                    print("    too few events")
                    continue
                analyse(rows, rng)
    finally:
        S5.wstats = original
    print("\nPOST HOC. Done. Copy the terminal output and send it to me.")


if __name__ == "__main__":
    main()
