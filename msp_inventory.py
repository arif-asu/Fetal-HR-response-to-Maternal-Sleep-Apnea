#!/usr/bin/env python3
"""
MSP inventory  (Step 1 of the event-locked fHR project)

What it does
  1. Reads EDF headers only (fast, no dependencies): channel labels, sampling rates, units, duration.
  2. Reads the annotation XML files (NSRR format): which event names exist and how many.
  3. Matches each EDF to its XML and reports unmatched files.
  4. Guesses which channels play which role (fetal HR, SpO2, nasal pressure, ...) -- GUESSES, you confirm.
  5. Quick QC of the fetal HR / maternal HR channels (needs numpy): is it a 2-s HR series or a waveform?

Usage
    python msp_inventory.py --root msp --out msp_inventory_out

Needs python >= 3.8. numpy is optional (only for step 5).
"""
import argparse
import csv
import os
import re
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

try:
    import numpy as np
except ImportError:  # step 5 is skipped without numpy
    np = None

ROLE_PATTERNS = {
    "fetal_hr": r"fetal|fhr|fecg|\bfet",
    "maternal_hr": r"maternal|mhr|^hr$|heart ?rate|pulse|^pr$",
    "spo2": r"spo2|sao2|\bsat",
    "nasal_pressure": r"nasal|nprs|n_press|pressure|cannula|^flow|airflow",
    "thermistor": r"therm|oronasal|\bnpt\b",
    "rip_chest": r"thor|chest|rib",
    "rip_abdomen": r"abd",
    "ecg": r"ecg|ekg",
    "eeg": r"eeg|^[cfo][1-4z]\b|^[cfo][1-4z][-_ ]",
    "eog": r"eog|\bloc\b|\broc\b|^e[12]\b",
    "emg_chin": r"chin|submental",
    "position": r"pos|body",
}


# ----------------------------------------------------------------------------- EDF
def read_edf_header(path):
    with open(path, "rb") as f:
        h = f.read(256)
        if len(h) < 256:
            raise ValueError("file shorter than an EDF header")
        ns = int(h[252:256].decode("ascii").strip())
        sh = f.read(256 * ns)
    hdr = {
        "version": h[0:8].decode("ascii", "replace").strip(),
        "start_date": h[168:176].decode("ascii", "replace").strip(),
        "start_time": h[176:184].decode("ascii", "replace").strip(),
        "header_bytes": int(h[184:192].decode("ascii").strip()),
        "reserved": h[192:236].decode("ascii", "replace").strip(),
        "n_records": int(h[236:244].decode("ascii").strip()),
        "rec_dur": float(h[244:252].decode("ascii").strip()),
        "ns": ns,
    }
    fields = [("label", 16), ("transducer", 80), ("physdim", 8), ("physmin", 8),
              ("physmax", 8), ("digmin", 8), ("digmax", 8), ("prefilter", 80),
              ("nsamp", 8), ("reserved", 32)]
    sigs = [dict() for _ in range(ns)]
    pos = 0
    for name, width in fields:
        for i in range(ns):
            sigs[i][name] = sh[pos:pos + width].decode("ascii", "replace").strip()
            pos += width
    for s in sigs:
        s["nsamp"] = int(s["nsamp"])
        for k in ("physmin", "physmax", "digmin", "digmax"):
            s[k] = float(s[k])
        s["fs"] = s["nsamp"] / hdr["rec_dur"] if hdr["rec_dur"] > 0 else float("nan")
    hdr["signals"] = sigs
    if hdr["n_records"] < 0:  # unknown record count: infer from file size
        rec_bytes = 2 * sum(s["nsamp"] for s in sigs)
        hdr["n_records"] = (os.path.getsize(path) - hdr["header_bytes"]) // rec_bytes
    hdr["duration_h"] = hdr["n_records"] * hdr["rec_dur"] / 3600.0
    return hdr


def read_channel(path, hdr, idx):
    """Physical values of one channel (needs numpy)."""
    nsamps = [s["nsamp"] for s in hdr["signals"]]
    rec_len = sum(nsamps)
    off = sum(nsamps[:idx])
    n = hdr["n_records"]
    raw = np.fromfile(path, dtype="<i2", offset=hdr["header_bytes"], count=n * rec_len)
    raw = raw[: (len(raw) // rec_len) * rec_len].reshape(-1, rec_len)
    d = raw[:, off:off + nsamps[idx]].reshape(-1).astype(float)
    s = hdr["signals"][idx]
    span = s["digmax"] - s["digmin"]
    gain = (s["physmax"] - s["physmin"]) / span if span != 0 else 1.0
    return (d - s["digmin"]) * gain + s["physmin"]


# ----------------------------------------------------------------------------- XML
def _strip(tag):
    return tag.split("}")[-1]


def read_events(path):
    root = ET.parse(path).getroot()
    events = []
    for el in root.iter():
        if _strip(el.tag) == "ScoredEvent":
            d = {_strip(c.tag): (c.text or "").strip() for c in el}
            name = d.get("EventConcept") or d.get("Name") or ""
            try:
                dur = float(d.get("Duration", "nan"))
            except ValueError:
                dur = float("nan")
            events.append({"name": name, "type": d.get("EventType", ""), "dur": dur})
    return events


# ----------------------------------------------------------------------------- helpers
def find_files(root):
    edfs, xmls, others = [], [], []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            p = os.path.join(dp, fn)
            low = fn.lower()
            if low.endswith(".edf"):
                edfs.append(p)
            elif low.endswith(".xml"):
                xmls.append(p)
            elif low.endswith(".csv"):
                others.append(p)
    return sorted(edfs), sorted(xmls), sorted(others)


def stem(p):
    return os.path.splitext(os.path.basename(p))[0].lower()


def match_xml(edfs, xmls):
    """Pair each EDF with the XML whose stem starts with the EDF stem (longest EDF stem wins)."""
    edf_stems = sorted({stem(e) for e in edfs}, key=len, reverse=True)
    pairs = {}
    for x in xmls:
        xs = stem(x)
        for es in edf_stems:
            if xs.startswith(es):
                pairs[x] = es
                break
    return pairs


def role_of(label):
    low = label.lower()
    return [r for r, pat in ROLE_PATTERNS.items() if re.search(pat, low)]


def hr_qc(path, hdr, idx, lo, hi):
    x = read_channel(path, hdr, idx)
    fs = hdr["signals"][idx]["fs"]
    ok = np.isfinite(x)
    xv = x[ok]
    n = len(x)
    if len(xv) == 0:
        return {"n": n, "fs": fs}
    q = {
        "n": n,
        "fs": round(fs, 4),
        "hours": round(n / fs / 3600.0, 2) if fs else float("nan"),
        "pct_nan": round(100 * (1 - ok.mean()), 2),
        "pct_zero": round(100 * float(np.mean(xv == 0)), 2),
        "pct_in_range": round(100 * float(np.mean((xv >= lo) & (xv <= hi))), 2),
        "median": round(float(np.median(xv)), 2),
        "p5": round(float(np.percentile(xv, 5)), 2),
        "p95": round(float(np.percentile(xv, 95)), 2),
    }
    if fs <= 2 and 60 <= q["median"] <= 200:
        q["kind_guess"] = "HR series (already averaged)"
    elif fs >= 50:
        q["kind_guess"] = "waveform? (raw ECG-like)"
    else:
        q["kind_guess"] = "unclear - look at it"
    return q


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="msp", help="folder that contains the MSP files (searched recursively)")
    ap.add_argument("--out", default="msp_inventory_out", help="output folder for CSV files")
    ap.add_argument("--fetal-regex", default=None, help="override regex for fetal HR channel labels")
    ap.add_argument("--maternal-regex", default=None, help="override regex for maternal HR channel labels")
    args = ap.parse_args()

    if args.fetal_regex:
        ROLE_PATTERNS["fetal_hr"] = args.fetal_regex
    if args.maternal_regex:
        ROLE_PATTERNS["maternal_hr"] = args.maternal_regex

    if not os.path.isdir(args.root):
        sys.exit(f"Folder not found: {args.root}  (use --root /full/path/to/msp)")
    os.makedirs(args.out, exist_ok=True)

    edfs, xmls, csvs = find_files(args.root)
    print(f"Found {len(edfs)} EDF, {len(xmls)} XML, {len(csvs)} CSV files under {args.root}")
    if not edfs:
        sys.exit("No EDF files found. Check --root.")

    # --- 1. EDF headers
    file_rows, chan_stats = [], defaultdict(lambda: {"files": 0, "fs": Counter(), "units": Counter()})
    headers, bad = {}, []
    for p in edfs:
        try:
            h = read_edf_header(p)
        except Exception as e:  # noqa: BLE001
            bad.append((p, str(e)))
            continue
        headers[p] = h
        file_rows.append({"file": os.path.basename(p), "version": h["version"], "start_date": h["start_date"],
                          "start_time": h["start_time"], "hours": round(h["duration_h"], 2),
                          "n_signals": h["ns"], "rec_dur_s": h["rec_dur"]})
        for s in h["signals"]:
            c = chan_stats[s["label"]]
            c["files"] += 1
            c["fs"][round(s["fs"], 4)] += 1
            c["units"][s["physdim"]] += 1
    write_csv(os.path.join(args.out, "files.csv"), file_rows,
              ["file", "version", "start_date", "start_time", "hours", "n_signals", "rec_dur_s"])
    if bad:
        print(f"WARNING: {len(bad)} EDF files could not be read:", *[f"  {b[0]}: {b[1]}" for b in bad], sep="\n")

    hours = [r["hours"] for r in file_rows]
    print(f"\nRecordings read: {len(file_rows)}; hours median {statistics.median(hours):.2f} "
          f"(min {min(hours):.2f}, max {max(hours):.2f})")

    # --- 2. channel table
    chan_rows = []
    for label, c in sorted(chan_stats.items(), key=lambda kv: -kv[1]["files"]):
        chan_rows.append({
            "label": label,
            "n_files": c["files"],
            "fs_hz": ";".join(f"{k}x{v}" for k, v in c["fs"].most_common()),
            "units": ";".join(f"{k or '?'}x{v}" for k, v in c["units"].most_common()),
            "role_guess": "|".join(role_of(label)),
        })
    write_csv(os.path.join(args.out, "channels.csv"), chan_rows, ["label", "n_files", "fs_hz", "units", "role_guess"])
    print(f"\n=== Channels ({len(chan_rows)} distinct labels) ===")
    print(f"{'label':28s} {'files':>5s}  {'fs (Hz)':22s} {'unit':8s} role guess")
    for r in chan_rows:
        print(f"{r['label'][:28]:28s} {r['n_files']:5d}  {r['fs_hz'][:22]:22s} {r['units'][:8]:8s} {r['role_guess']}")
    partial = [r["label"] for r in chan_rows if r["n_files"] < len(file_rows)]
    if partial:
        print(f"\nLabels NOT present in every file ({len(partial)}): {', '.join(partial[:15])}"
              f"{' ...' if len(partial) > 15 else ''}")

    # --- 3. XML events
    pairs = match_xml(edfs, xmls)
    matched_edf = set(pairs.values())
    unmatched_edf = [os.path.basename(e) for e in edfs if stem(e) not in matched_edf]
    print(f"\nXML matched to EDF: {len(pairs)} of {len(xmls)} XML; EDF without XML: {len(unmatched_edf)}")
    if unmatched_edf:
        print("  e.g.", ", ".join(unmatched_edf[:5]))
    ev_files, ev_count, ev_dur, ev_type = defaultdict(set), Counter(), defaultdict(list), {}
    for x in xmls:
        try:
            evs = read_events(x)
        except Exception as e:  # noqa: BLE001
            print(f"  WARNING: cannot parse {x}: {e}")
            continue
        for e in evs:
            ev_files[e["name"]].add(x)
            ev_count[e["name"]] += 1
            ev_type[e["name"]] = e["type"]
            if e["dur"] == e["dur"]:
                ev_dur[e["name"]].append(e["dur"])
    ev_rows = []
    for name, n in ev_count.most_common():
        d = ev_dur[name]
        ev_rows.append({"event": name, "type": ev_type[name], "n_events": n, "n_files": len(ev_files[name]),
                        "median_dur_s": round(statistics.median(d), 1) if d else ""})
    write_csv(os.path.join(args.out, "events.csv"), ev_rows, ["event", "type", "n_events", "n_files", "median_dur_s"])
    print(f"\n=== Annotation events ({len(ev_rows)} distinct names) ===")
    print(f"{'event':44s} {'n_events':>8s} {'n_files':>7s} {'med dur':>8s}")
    for r in ev_rows[:40]:
        print(f"{r['event'][:44]:44s} {r['n_events']:8d} {r['n_files']:7d} {str(r['median_dur_s']):>8s}")
    if len(ev_rows) > 40:
        print(f"... {len(ev_rows) - 40} more in events.csv")
    arousal_like = [r["event"] for r in ev_rows if re.search(r"arous", r["event"], re.I)]
    print("\nArousal-like event names:", arousal_like if arousal_like else "NONE FOUND (we need to look further)")

    # --- 4. role summary
    print("\n=== Role guesses (CONFIRM THESE BY HAND) ===")
    roles = defaultdict(list)
    for r in chan_rows:
        for role in role_of(r["label"]):
            roles[role].append(f"{r['label']}[{r['fs_hz'].split(';')[0].split('x')[0]}Hz,{r['n_files']}f]")
    for role in ROLE_PATTERNS:
        print(f"  {role:15s}: {', '.join(roles[role]) if roles[role] else '-- none --'}")

    # --- 5. HR QC
    if np is None:
        print("\nnumpy not installed: skipping HR channel QC (pip install numpy)")
    else:
        qc_rows = []
        fetal_re = re.compile(ROLE_PATTERNS["fetal_hr"], re.I)
        mat_re = re.compile(ROLE_PATTERNS["maternal_hr"], re.I)
        for p, h in headers.items():
            for i, s in enumerate(h["signals"]):
                lab = s["label"]
                role = "fetal_hr" if fetal_re.search(lab) else ("maternal_hr" if mat_re.search(lab) else None)
                if role is None:
                    continue
                try:
                    q = hr_qc(p, h, i, *((100, 180) if role == "fetal_hr" else (50, 130)))
                except Exception as e:  # noqa: BLE001
                    q = {"kind_guess": f"read error: {e}"}
                q.update({"file": os.path.basename(p), "label": lab, "role": role})
                qc_rows.append(q)
        flds = ["file", "role", "label", "fs", "hours", "n", "pct_nan", "pct_zero", "pct_in_range",
                "median", "p5", "p95", "kind_guess"]
        write_csv(os.path.join(args.out, "hr_qc.csv"), qc_rows, flds)
        print(f"\n=== HR channel QC ({len(qc_rows)} channel-files; full table in hr_qc.csv) ===")
        for role in ("fetal_hr", "maternal_hr"):
            rows = [r for r in qc_rows if r["role"] == role]
            if not rows:
                print(f"  {role}: no channel matched. Use --{role.split('_')[0]}-regex with the real label.")
                continue
            kinds = Counter(r.get("kind_guess", "?") for r in rows)
            good = [r["pct_in_range"] for r in rows if isinstance(r.get("pct_in_range"), (int, float))]
            lo_hi = "100-180" if role == "fetal_hr" else "50-130"
            print(f"  {role}: {len(rows)} channel-files, labels {sorted({r['label'] for r in rows})}")
            print(f"     kind: {dict(kinds)}")
            if good:
                print(f"     % of samples inside {lo_hi} bpm (only meaningful for an HR series): "
                      f"median {statistics.median(good):.1f}, min {min(good):.1f}")

    print(f"\nDone. CSV files are in: {os.path.abspath(args.out)}")
    print("Send me: the 'Channels' table, the 'Annotation events' table and the 'HR channel QC' summary above.")


if __name__ == "__main__":
    main()
