#!/usr/bin/env python3
"""
MSP step 2b: is the time axis of the 1 Hz HR channels (FHR2 / MHR2) correct?
(needs msp_inventory.py, msp_step1c.py and msp_step2_qc.py in the same folder)

Why this test
  Step 2 refuted the 'every other sample is zero' idea: maternal samples are contiguous 1 Hz values.
  The zeros are mostly OUTSIDE a Monica span of only ~4.4 h (median) although the PSG lasts ~8-9 h, and
  only ~37% of sleep time is covered. The paper describes monitoring through most of the night.
  Two explanations:
    H1: the device really delivered only ~4.4 h, and the time axis is right.
    H2: the series holds one value per 2 s (0.5 Hz) but is stored/labelled as 1 Hz, so the axis is
        compressed by a factor of 2 (real span would be ~8.9 h, a normal night).
  Decisive test: the same EDF contains the oximeter Pulse channel (10 Hz, bpm) = maternal heart rate on the
  true PSG clock. Find where a 20-minute stretch of MHR2 matches Pulse, assuming
        scale 1:  MHR2[i]  <->  Pulse at second  (a + i)
        scale 2:  MHR2[i]  <->  Pulse at second  (a + 2 i)
  The right scale gives a high, sharp correlation peak; the wrong one gives a low flat one.

Usage:
    python3 msp_step2b_timescale.py --root ~/msp --n 12
"""
import argparse
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step2_qc import read_channel, valid  # noqa: E402

L = 1200  # samples of MHR2 used for matching (20 min at 1 Hz, 40 min if scale 2)


def interp_fill(x, ok):
    if ok.sum() < 2:
        return np.zeros_like(x)
    idx = np.arange(len(x))
    return np.interp(idx, idx[ok], x[ok])


def ncc_all(x, y):
    """Pearson correlation of x (len L) with every length-L window of y. x must be zero-mean, unit-std."""
    n = len(x)
    if len(y) < n + 10:
        return np.array([])
    num = np.correlate(y, x, mode="valid")
    c1 = np.cumsum(np.r_[0.0, y])
    c2 = np.cumsum(np.r_[0.0, y * y])
    mean = (c1[n:] - c1[:-n]) / n
    var = np.maximum((c2[n:] - c2[:-n]) / n - mean ** 2, 1e-6)
    return num / (n * np.sqrt(var))


def peak(c, guard=120):
    if not len(c):
        return None, float("nan"), float("nan")
    k = int(np.argmax(c))
    lo, hi = max(0, k - guard), min(len(c), k + guard + 1)
    rest = np.concatenate([c[:lo], c[hi:]])
    return k, float(c[k]), float(rest.max()) if len(rest) else float("nan")


def best_window(vm, first, last):
    """start index of the L-sample window inside [first,last] with the highest fraction of valid samples."""
    cs = np.cumsum(np.r_[0, vm.astype(int)])
    starts = np.arange(first, max(first + 1, last - L))
    frac = (cs[starts + L] - cs[starts]) / L
    j = int(np.argmax(frac))
    return int(starts[j]), float(frac[j])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    d = os.path.join(a.root, "original", "PSG")
    ids = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".edf"))
    step = max(1, len(ids) // a.n)
    print(f"{'woman':9s} {'EDF h':>6s} {'valid from-to (h)':>18s} {'span h':>6s} {'2x span':>7s} | "
          f"{'scale1: r (2nd)':>16s} {'a (s)':>7s} | {'scale2: r (2nd)':>16s} {'a (s)':>7s} | verdict")
    verdicts = []
    rows_for_hint = []
    for sid in ids[::step][: a.n + 4]:
        if len(verdicts) >= a.n:
            break
        p = os.path.join(d, sid + ".edf")
        h = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(h["signals"])}
        if not all(k in idx for k in ("MHR2", "Pulse")):
            continue
        m = read_channel(p, h, idx["MHR2"])
        pu = read_channel(p, h, idx["Pulse"])
        fs_p = h["signals"][idx["Pulse"]]["fs"]
        k = int(round(fs_p))
        pu1 = pu[: (len(pu) // k) * k].reshape(-1, k).mean(axis=1)  # 1 Hz, true PSG clock
        okp = valid(pu1)
        if okp.mean() < 0.5:
            print(f"{sid[4:]:9s} pulse channel mostly invalid ({okp.mean():.0%}), skipped")
            continue
        pu1 = interp_fill(pu1, okp)
        vm = valid(m)
        mi = np.flatnonzero(vm)
        if len(mi) < L + 100:
            continue
        first, last = int(mi[0]), int(mi[-1])
        s0, frac = best_window(vm, first, last)
        x = interp_fill(m[s0:s0 + L], vm[s0:s0 + L])
        if x.std() < 1.0:
            continue
        x = (x - x.mean()) / x.std()
        k1, r1, r1b = peak(ncc_all(x, pu1))
        best2 = (None, -9, -9, 0)
        for par in (0, 1):
            k2, r2, r2b = peak(ncc_all(x, pu1[par::2]))
            if k2 is not None and r2 > best2[1]:
                best2 = (k2, r2, r2b, par)
        a1 = None if k1 is None else k1 - s0  # offset of MHR2 sample i vs Pulse second (scale 1): Pulse index = i + a1
        a2 = None if best2[0] is None else 2 * best2[0] + best2[3] - 2 * s0
        verdict = "unclear"
        if r1 > 0.5 and r1 - best2[1] > 0.15:
            verdict = "scale 1 (axis OK)"
        elif best2[1] > 0.5 and best2[1] - r1 > 0.15:
            verdict = "scale 2 (axis compressed)"
        verdicts.append(verdict)
        print(f"{sid[4:]:9s} {h['duration_h']:6.2f} {first / 3600:8.2f} - {last / 3600:<7.2f} "
              f"{(last - first) / 3600:6.2f} {2 * (last - first) / 3600:7.2f} | "
              f"{r1:7.2f} ({r1b:4.2f}) {a1:7d} | {best2[1]:7.2f} ({best2[2]:4.2f}) {a2:7d} | {verdict}")
        rows_for_hint.append((h["duration_h"], (last - first) / 3600))
    print("\nVerdict counts:", {v: verdicts.count(v) for v in sorted(set(verdicts))})
    if rows_for_hint:
        print(f"median EDF {statistics.median(r[0] for r in rows_for_hint):.2f} h; "
              f"median valid span {statistics.median(r[1] for r in rows_for_hint):.2f} h "
              f"(x2 = {2 * statistics.median(r[1] for r in rows_for_hint):.2f} h)")
    print("""
How to read it:
  r   = best Pearson correlation between MHR2 and Pulse for that scale; (2nd) = best value elsewhere (peak should
        stand clearly above it).
  a   = where the match sits: Pulse index = a + i (scale 1) or a + 2 i (scale 2), in seconds from EDF start.
  scale 1 wins with r > 0.6 and a close to 0 (within a few seconds)  -> the time axis is fine, the device really
                                                                        covered only part of the night.
  scale 2 wins                                                       -> the 1 Hz label is wrong by a factor 2.
  neither wins                                                       -> send me the table, we need another test.""")


if __name__ == "__main__":
    main()
