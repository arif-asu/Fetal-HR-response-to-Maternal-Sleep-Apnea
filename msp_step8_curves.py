#!/usr/bin/env python3
"""
MSP step 8: event-locked, chance-controlled time curves of maternal (mHR) and fetal (fHR) heart rate, five groups,
with 95% cluster-bootstrap bands (data for Figure 2 of the paper)
(needs the patched msp_step5_robustness.py and the other scripts in the same folder)

Same pipeline as steps 4 and 5: same events, same matched controls (same random draws), same windows.
For every event and every control window the curve is   value at lag L  minus  mean of its own baseline [t0-40, t0-10]
(sample at 2*i + a seconds), lags -40 ... +60 s in 2-s steps. Chance-controlled curve of an event = event curve minus the
mean of its controls' curves. Per group: every woman's mean curve (women with >= 2 events, as in step 4), then the mean over
women; the band is a bootstrap over women (1000 resamples).

Outputs
  - a table of the fHR curves in the layout of step 4, section 4  (the first table must equal that one)
  - key numbers for mHR (the positive control): peak, its lag, and the first lag at which the band excludes zero
  - <out>/step8_curves.csv   (channel, group, lag_s, mean, lo, hi, n_women, n_events)
  - <out>/step8_curves.png   (needs matplotlib; skipped with a message if it is missing)
Descriptive only: no test is done here.

Usage:
    python3 msp_step8_curves.py --root ~/msp
"""
import argparse
import bisect
import csv
import os
import sys
import time
import warnings
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msp_inventory import np, read_edf_header  # noqa: E402
from msp_step2_qc import read_channel, valid  # noqa: E402
from msp_step4_analysis import GROUPS, MIN_CTRL, N_CTRL, SEED, win_values  # noqa: E402
import msp_step5_robustness as S5  # noqa: E402

LAGS = np.arange(-40, 62, 2)
NB = 1000
warnings.filterwarnings("ignore", category=RuntimeWarning)


def attach_mhr(prep, root):
    d_psg = os.path.join(root, "original", "PSG")
    for w, P in prep.items():
        p = os.path.join(d_psg, "msp-" + w + ".edf")
        hd = read_edf_header(p)
        idx = {s["label"]: i for i, s in enumerate(hd["signals"])}
        P["m"] = read_channel(p, hd, idx["MHR2"])


def curve(x, vx, a, t0, base):
    ii = np.rint((t0 + LAGS - a) / 2.0).astype(int)
    ok = (ii >= 0) & (ii < len(x))
    cur = np.full(len(LAGS), np.nan)
    good = ok.copy()
    good[ok] = vx[ii[ok]]
    cur[good] = x[ii[good]] - base
    return cur


def base_mean(x, vx, a, t0, min_cov):
    B, cov, _ = win_values(x, vx, t0 - 40, t0 - 10, a)
    return float(B.mean()) if (cov >= min_cov and len(B) >= 3) else None


def curves_for(x, vx, a, t, base):
    return curve(x, vx, a, t, base) if base is not None else np.full(len(LAGS), np.nan)


def run(prep):
    out = []
    for w, P in prep.items():
        f, m, a = P["f"], P["m"], P["a"]
        vf, vm = valid(f), valid(m)
        ep_s, ep_t, pos_s, pos_t = P["ep_s"], P["ep_t"], P["pos_s"], P["pos_t"]

        def stage_at(t):
            j = bisect.bisect_right(ep_s, t) - 1
            return ep_t[j] if j >= 0 and t < ep_s[j] + 31 else None

        def pos_at(t):
            j = bisect.bisect_right(pos_s, t) - 1
            return pos_t[j] if j >= 0 else "POSITION-UNKNOWN"

        from collections import defaultdict as dd
        pool = dd(list)
        for s0 in ep_s:
            if 60 < s0 < P["dur_s"] - 100 and not P["bad"][int(s0)]:
                pool[(S5.stage_group(stage_at(s0), 2), "supine" if pos_at(s0) == "POSITION-SUPINE" else "other")].append(s0)
        for key in list(pool):
            pool[key] = [t for t in pool[key] if win_values(f, vf, t - 40, t + 60, a)[1] >= 0.8]
        rng = np.random.default_rng([SEED, int("".join(ch for ch in w if ch.isdigit()) or 0)])
        for e in sorted(P["events"], key=lambda r: (r["kind"], float(r["start_s"]))):
            t0, d = float(e["start_s"]), float(e["dur_s"])
            ws = S5.wstats(f, vf, a, t0, d, 0.8)
            if ws is None:
                continue
            key = (S5.stage_group(e["stage"], 2), "supine" if e["pos"] == "POSITION-SUPINE" else "other")
            cand = pool.get(key, [])
            draw = [cand[i] for i in rng.permutation(len(cand))[:N_CTRL]] if cand else []
            cs = []
            for t in draw:
                c = S5.wstats(f, vf, a, t, d, 0.8)
                if c is not None:
                    cs.append((t, c))
            if len(cs) < MIN_CTRL:
                continue
            ef = curve(f, vf, a, t0, ws["mean_B"])
            em = curves_for(m, vm, a, t0, base_mean(m, vm, a, t0, 0.5))
            cf = np.stack([curve(f, vf, a, t, c["mean_B"]) for t, c in cs])
            cm = np.stack([curves_for(m, vm, a, t, base_mean(m, vm, a, t, 0.5)) for t, _ in cs])
            out.append({"id": w, "group": e["group"], "fhr": ef - np.nanmean(cf, axis=0), "mhr": em - np.nanmean(cm, axis=0)})
    return out


def aggregate(events, chan, rng):
    res = {}
    for g in GROUPS:
        per_w = defaultdict(list)
        for r in events:
            if r["group"] == g:
                per_w[r["id"]].append(r[chan])
        wm = [np.nanmean(np.stack(c), axis=0) for c in per_w.values() if len(c) >= 2]
        if not wm:
            continue
        W = np.stack(wm)
        mean = np.nanmean(W, axis=0)
        bs = np.stack([np.nanmean(W[rng.integers(0, len(W), len(W))], axis=0) for _ in range(NB)])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        res[g] = {"mean": mean, "lo": lo, "hi": hi, "n_women": len(W), "n_women_total": len(per_w),
                  "n_events": sum(len(c) for c in per_w.values()),
                  "n_events_plotted": sum(len(c) for c in per_w.values() if len(c) >= 2)}
    return res


def first_sig(res_g, lo_lag=-30, hi_lag=40):
    sel = np.flatnonzero((LAGS >= lo_lag) & (LAGS <= hi_lag))
    sig = (res_g["lo"] > 0) | (res_g["hi"] < 0)
    for k in range(len(sel) - 1):
        if sig[sel[k]] and sig[sel[k + 1]]:
            return int(LAGS[sel[k]])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/msp"))
    ap.add_argument("--out", default="msp_inventory_out")
    a_ = ap.parse_args()
    if np is None:
        sys.exit("numpy required")
    t_start = time.time()
    prep, _ = S5.prepare(a_.root, a_.out)
    attach_mhr(prep, a_.root)
    events = run(prep)
    print(f"{len(events)} events with curves in {len({r['id'] for r in events})} women ({time.time() - t_start:.0f} s)")
    rng = np.random.default_rng(SEED)
    res = {"fHR": aggregate(events, "fhr", rng), "mHR": aggregate(events, "mhr", rng)}

    print("\n======== fHR: chance-controlled change, event minus matched controls (bpm; mean of women means) ========")
    print("  (must equal the table in step 4, section 4)")
    print(f"  {'lag (s)':>8s} " + " ".join(f"{g:>13s}" for g in GROUPS))
    for j, L in enumerate(LAGS):
        if L % 4 == 0:
            print(f"  {L:8d} " + " ".join(f"{res['fHR'][g]['mean'][j]:+13.2f}" if g in res["fHR"] else f"{'':>13s}" for g in GROUPS))

    print("\n======== mHR (positive control): same curves for the mother's heart rate ========")
    print(f"  {'lag (s)':>8s} " + " ".join(f"{g:>13s}" for g in GROUPS))
    for j, L in enumerate(LAGS):
        if L % 4 == 0:
            print(f"  {L:8d} " + " ".join(f"{res['mHR'][g]['mean'][j]:+13.2f}" if g in res["mHR"] else f"{'':>13s}" for g in GROUPS))
    print("\n  key numbers (mHR): extreme of the mean curve between -10 and +40 s, its 95% band, and the first lag (from -30 s)")
    print("  at which the band excludes zero for two consecutive lags")
    for g in GROUPS:
        if g not in res["mHR"]:
            continue
        r = res["mHR"][g]
        sel = np.flatnonzero((LAGS >= -10) & (LAGS <= 40))
        k = sel[int(np.nanargmax(np.abs(r["mean"][sel])))]
        print(f"    {g:12s} women {r['n_women']:3d} events {r['n_events']:5d}: extreme {r['mean'][k]:+6.2f} bpm at {int(LAGS[k]):+d} s "
              f"[{r['lo'][k]:+.2f}, {r['hi'][k]:+.2f}]; first significant lag {first_sig(r)}")
    print("\n  key numbers (fHR): largest absolute value of the mean curve between -10 and +40 s and its band")
    for g in GROUPS:
        if g not in res["fHR"]:
            continue
        r = res["fHR"][g]
        sel = np.flatnonzero((LAGS >= -10) & (LAGS <= 40))
        k = sel[int(np.nanargmax(np.abs(r["mean"][sel])))]
        print(f"    {g:12s} {r['mean'][k]:+6.2f} bpm at {int(LAGS[k]):+d} s [{r['lo'][k]:+.2f}, {r['hi'][k]:+.2f}]")

    os.makedirs(a_.out, exist_ok=True)
    p_csv = os.path.join(a_.out, "step8_curves.csv")
    with open(p_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["channel", "group", "lag_s", "mean", "lo", "hi", "n_women", "n_events"])
        for chan in ("mHR", "fHR"):
            for g, r in res[chan].items():
                for j, L in enumerate(LAGS):
                    wr.writerow([chan, g, int(L), f"{r['mean'][j]:.4f}", f"{r['lo'][j]:.4f}", f"{r['hi'][j]:.4f}", r["n_women"], r["n_events"]])
    print(f"\ncurve data: {p_csv}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, len(GROUPS), figsize=(3.1 * len(GROUPS), 5.6), sharex=True, sharey="row")
        for row, chan in enumerate(("mHR", "fHR")):
            for col, g in enumerate(GROUPS):
                ax = axes[row, col]
                if g in res[chan]:
                    r = res[chan][g]
                    ax.fill_between(LAGS, r["lo"], r["hi"], alpha=0.25, linewidth=0, color="tab:red" if chan == "mHR" else "tab:blue")
                    ax.plot(LAGS, r["mean"], linewidth=1.4, color="tab:red" if chan == "mHR" else "tab:blue")
                    if row == 0:
                        ax.set_title(f"{g}: {r['n_events']} events, {r['n_women_total']} women\n(curve from {r['n_events_plotted']} events of {r['n_women']} women with >= 2 events)", fontsize=7)
                ax.axvline(0, color="grey", linewidth=0.7, linestyle="--")
                ax.axhline(0, color="grey", linewidth=0.7)
                if col == 0:
                    ax.set_ylabel(f"{chan} change (bpm)\nevent minus controls", fontsize=8)
                if row == 1:
                    ax.set_xlabel("seconds from event onset", fontsize=8)
                ax.tick_params(labelsize=7)
        fig.tight_layout()
        p_png = os.path.join(a_.out, "step8_curves.png")
        fig.savefig(p_png, dpi=200)
        print(f"figure: {p_png}")
    except ImportError:
        print("matplotlib is not installed: figure skipped (the CSV has everything needed to draw it)")
    print("\nDone. Copy the terminal output and send it to me; open the PNG yourself.")


if __name__ == "__main__":
    main()
