"""Round 6 label audit: per-video time fix and grade from the gta-data registry (snapshot 39a16a6), and a comparison with
this repo's own evidence probe (scripts/listen_evidence.py -> time_fix_r6.json) on dev.

    . outputs/cache/runlogs/env7raw.sh; $P scripts/listen_registry_fix.py

time_fix_r7.json {videos: {id: {abs_s, drift_s_per_s, grade, evidence50, source}}}: abs_s = the registry's
time_offset_s (audio time = reader time + offset + drift * reader time; drift from the video's reader meta file when
it has time_drift_s_per_s). Read by train_listen.apply_time_fix when LISTEN_TIME_FIX points to it (env7.sh).
Videos without a registry offset get no entry (their items keep the Basic Pitch offset) and are listed.

Latency re-centring: the registry offset is the peak of the audit statistic (gta-data scripts/label_audit.py stores
best_offset as is). On lesson audio it sits a near-constant ~70-80 ms after the onsets that Basic Pitch, our model
(both ~0 ms on exact GuitarSet labels) and this repo's latency-corrected probe find. abs_s is therefore the registry
offset minus one global constant REG_LAT_S = the median (registry - own probe abs_s) over train + dev grade-A videos
with a clear own offset (detector-free; no Basic Pitch, no model). The raw registry value is kept as reg_offset_s.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402

OUT = ld.CACHE / "time_fix_r7.json"
OWN = ld.CACHE / "time_fix_r6.json"
MD = ROOT / "results/listening-registry-vs-probe.md"


def own_grade(c):
    return "A" if c >= 0.6 else "B" if c >= 0.35 else "C"


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="39a16a6", help="registry snapshot commit (LISTEN_SNAPSHOT must point to it)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-recentre", action="store_true", help="registry offsets already latency-corrected (516262d+)")
    ap.add_argument("--md", default=str(MD))
    a = ap.parse_args()
    reg = TL.registry()
    sc = TL.screen_items()
    roles = TL.screen_roles(sc)
    fix, missing = {}, Counter()
    for d in sc:
        v, r = d["id"], reg.get(d["id"], {})
        if roles.get(v, "excluded") == "excluded":
            continue
        off = fnum(r.get("time_offset_s"))
        if off is None:
            missing[(roles[v], r.get("label_grade", ""))] += 1
            continue
        meta = ld.SL_DIR / f"{v}.meta.json"
        drift = 0.0
        if meta.exists():
            m = json.loads(meta.read_text())
            drift = float(m.get("time_drift_s_per_s") or 0.0)
            mo = fnum(m.get("time_offset_s"))
            if mo is not None and abs(mo - off) > 1e-3:
                print("meta / registry offset differ", v, mo, off)
        fix[v] = {"reg_offset_s": off, "drift_s_per_s": drift, "grade": r.get("label_grade", ""),
                  "evidence50": fnum(r.get("label_evidence50")), "item_offset_s": d.get("offset_s", 0.0),
                  "role": roles[v], "channel": r.get("channel", d["channel"]), "source": f"registry_{a.tag}"}
    own = json.loads(OWN.read_text())["videos"] if OWN.exists() else {}
    dif = [x["reg_offset_s"] - own[v]["abs_s"] for v, x in fix.items()
           if x["grade"] == "A" and x["role"] in ("train", "dev") and own.get(v, {}).get("source") == "own"]
    lat = float(np.median(dif)) if dif else 0.0
    print(f"registry - own probe offset over {len(dif)} grade-A train/dev videos: median {lat:.4f}, "
          f"share within 20 ms {np.mean(np.abs(np.array(dif) - 0.0) <= 0.02):.3f}")
    if a.no_recentre:
        lat = 0.0
    for x in fix.values():
        x["abs_s"] = round(x["reg_offset_s"] - lat, 4)
    print(f"registry latency vs own probe: median {lat:.4f} s over {len(dif)} videos (p10 {np.quantile(dif, .1):.3f}, "
          f"p90 {np.quantile(dif, .9):.3f})")
    Path(a.out).write_text(json.dumps({"snapshot": a.tag, "reg_lat_s": round(lat, 4), "reg_lat_n": len(dif),
                               "videos": fix}, indent=1))
    print("fix", len(fix), Counter((x["role"], x["grade"]) for x in fix.values()), "no offset", dict(missing))
    # comparison with the own probe on dev (raw registry offsets: the 30 ms rule is about them)
    lines = [f"# Registry label audit (gta-data {a.tag}) vs this repo's evidence probe", "",
             "Dev videos. reg = registry time_offset_s / label_grade / label_evidence50; own = scripts/listen_evidence.py "
             "(abs_s vs raw reader times, latency-corrected; grade from its ceil50: A >= .6, B .35-.6, C below). "
             "flag: offsets differ by more than 30 ms (raw registry; and after the registry latency re-centring), or grades differ.", "",
             "| video | channel | reg offset | reg - lat | own offset | diff ms | diff after lat ms | reg grade | own grade | reg ev50 | own ceil50 | own source | flag |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n_flag = Counter()
    for role in ("dev", "test"):
        for v, x in sorted(fix.items(), key=lambda kv: (kv[1]["channel"], kv[0])):
            if x["role"] != role or v not in own:
                continue
            o = own[v]
            dms = round((o["abs_s"] - x["reg_offset_s"]) * 1000)
            dlat = round((o["abs_s"] - x["abs_s"]) * 1000)
            og = own_grade(o["ceil50"])
            fl = ",".join(k for k, c in (("offset", abs(dms) > 30), ("offset_after_lat", abs(dlat) > 30),
                                         ("grade", og != x["grade"])) if c)
            n_flag[(role, "offset")] += abs(dms) > 30
            n_flag[(role, "offset_after_lat")] += abs(dlat) > 30
            n_flag[(role, "grade")] += og != x["grade"]
            n_flag[(role, "n")] += 1
            if role == "dev":
                lines.append(f"| {v} | {x['channel']} | {x['reg_offset_s']:.3f} | {x['abs_s']:.3f} | {o['abs_s']:.3f} | {dms} | {dlat} | {x['grade']} | {og} | "
                             f"{x['evidence50']} | {o['ceil50']:.3f} | {o['source']} | {fl} |")
    lines += ["", f"Counts: {dict(n_flag)} (test is counted only, not inspected video by video)."]
    Path(a.md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
