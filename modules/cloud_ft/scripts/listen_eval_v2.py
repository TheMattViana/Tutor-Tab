"""Round 4 scoring under split v2.1 (frozen gta-data snapshot): detection and end to end, per held-out channel and
per style, raw and cleaned references, bootstrap intervals over videos.

    LISTEN_ITEMS=items_r4 LISTEN_SPLIT=v2 LISTEN_SNAPSHOT=outputs/cache/listening/snap_40a91e0 \
    python scripts/listen_eval_v2.py --split dev  --dets basic_pitch,r4-s0 --stems mix,guitar --out ...
    python scripts/listen_eval_v2.py --split test --dets basic_pitch,r4-s0,r4-s1,r4-s2 --stems guitar --out ...

Items: usable on-screen items whose role is `split` (registry-accepted, v2.1 side, snapshot), plus GuitarSet player 04
(dev) or 05 (test). Detectors: basic_pitch (on the same audio), any run with thresholds.json (its dev-tuned point),
fusion_<run> (scripts/listen_fusion.py notes). Per-file scores are cached in <out>.files.jsonl, so reruns resume.
Groups: all lessons; held-out channels (v2.1 'unseen_channels_test') one by one and together; the other (seen-channel)
test videos; each registry style (jazz has no training video: out-of-style); GuitarSet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import listen_stems as LS  # noqa: E402
import train_listen as TL  # noqa: E402
from tutortab import listen_data as ld  # noqa: E402
from tutortab.tab_io import notes_from_basic_pitch_csv  # noqa: E402


def split_items(split):
    sc = TL.screen_items()
    roles = TL.screen_roles(sc)
    gs_player = {"dev": "04", "test": "05"}[split]
    gs = [d for d in TL.gs_items() if d["player"] == gs_player]
    return gs, [d for d in sc if roles.get(d["id"]) == split]


def heldout():
    snap = ld.snapshot_dir()
    f = (snap / "split_v2.json") if snap else ld.SPLIT_V2
    return json.loads(f.read_text())["unseen_channels_test"]


def det_notes(det, it, stem, dev):
    import report_listen as RL
    if det == "basic_pitch":
        if stem == "mix":
            return RL.bp_notes(it)
        f = ld.CACHE / "stems" / "bp" / stem / f"{LS.stem_name(it)}.csv"
        return notes_from_basic_pitch_csv(f) if f.exists() else None
    return LS.model_notes(det, it, stem, dev)


def main():
    import listen_e2e as E
    import report_listen as RL
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--dets", required=True)
    ap.add_argument("--stems", default="mix")
    ap.add_argument("--refs", default="raw,clean")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default="", help="video ids to leave out (e.g. label_usable = 0 in a newer registry)")
    ap.add_argument("--drop-channels", default="", help="registry channel names to leave out (comma list)")
    a = ap.parse_args()
    dev = TL.device()
    gs, sc = split_items(a.split)
    if a.exclude:
        drop = set(a.exclude.split(","))
        sc = [d for d in sc if d["id"] not in drop]
    reg = TL.registry()
    if a.drop_channels:
        dc = set(a.drop_channels.split(","))
        sc = [d for d in sc if reg.get(d["id"], {}).get("channel") not in dc]
    held = set(heldout())
    cache_f = Path(a.out + ".files.jsonl")
    done = {}
    if cache_f.exists():
        for l in cache_f.read_text().splitlines():
            r = json.loads(l)
            done[(r["det"], r["stem"], r["ref"], r["file"])] = r
    refs = {"raw": TL.ref_tab, "clean": LS.ref_tab_clean}
    with open(cache_f, "a") as fh:
        for stem in a.stems.split(","):
            pool = E.Pool(cnn_tag=stem)
            for det in a.dets.split(","):
                for it in gs + sc:
                    if stem != "mix" and not (LS.STEMS / stem / f"{LS.stem_name(it)}.wav").exists():
                        continue
                    todo = [r for r in a.refs.split(",") if (det, stem, r, it["id"]) not in done]
                    if not todo:
                        continue
                    notes = det_notes(det, it, stem, dev)
                    if notes is None:
                        continue
                    if it["kind"] == "screen":
                        notes = TL.notes_in_windows(notes, TL.merged_windows(it["spans"], 3.0))
                    for ref in todo:
                        if ref == "clean" and it["kind"] == "screen" and not (TL.CLEAN_DIR / f"{it['id']}.json").exists():
                            continue
                        d = TL.detect_scores([it], {it["id"]: notes}, ref_fn=refs[ref])[0]
                        e = E.e2e_file(pool, LS.stem_item(it, stem), notes, refs[ref], tol100=True)
                        r = reg.get(it["id"], {})
                        rec = {"det": det, "stem": stem, "ref": ref, "file": it["id"],
                               "channel": "guitarset" if it["kind"] == "guitarset" else r.get("channel", it["channel"]),
                               "style": "guitarset" if it["kind"] == "guitarset" else (r.get("style") or "unknown"),
                               "recall_50ms": d["recall_50ms"], "precision_50ms": d["precision_50ms"],
                               "recall_100ms": d["recall_100ms"], "precision_100ms": d["precision_100ms"],
                               "e2e_recall": e["e2e_recall"], "e2e_precision": e["e2e_precision"],
                               "e2e_recall_100": e["e2e_recall_100"], "e2e_precision_100": e["e2e_precision_100"]}
                        done[(det, stem, ref, it["id"])] = rec
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                    print(det, stem, it["id"], flush=True)
    # aggregate
    res = {}
    for (det, stem, ref, _), _r in done.items():
        res.setdefault(f"{det}|{stem}|{ref}", None)
    out = {"split": a.split, "heldout_channels": sorted(held), "groups": {}, "files": {}}
    for key in res:
        det, stem, ref = key.split("|")
        rows = [r for (d, s, rf, _), r in done.items() if (d, s, rf) == (det, stem, ref)]
        groups = {"guitarset": [r for r in rows if r["channel"] == "guitarset"]}
        les = [r for r in rows if r["channel"] != "guitarset"]
        groups["lessons_all"] = les
        if a.split == "test":
            groups["heldout_all"] = [r for r in les if r["channel"] in held]
            groups["seen_channel_test"] = [r for r in les if r["channel"] not in held]
            for c in sorted(held):
                groups[f"channel:{c}"] = [r for r in les if r["channel"] == c]
        for c in sorted({r["channel"] for r in les}):
            groups.setdefault(f"channel:{c}", [r for r in les if r["channel"] == c])
        for st in sorted({r["style"] for r in les}):
            groups[f"style:{st}"] = [r for r in les if r["style"] == st]
        for g, rs in groups.items():
            if not rs:
                continue
            out["groups"].setdefault(g, {})[key] = {
                "videos": len(rs), "recall_50": RL.bootstrap(rs, "recall_50ms"),
                "precision_50": RL.bootstrap(rs, "precision_50ms"), "f1_50": RL.f1_boot(rs, "50ms"),
                "e2e_recall": RL.bootstrap(rs, "e2e_recall"), "e2e_precision": RL.bootstrap(rs, "e2e_precision"),
                "recall_100": RL.bootstrap(rs, "recall_100ms"), "precision_100": RL.bootstrap(rs, "precision_100ms"),
                "f1_100": RL.f1_boot(rs, "100ms"), "e2e_recall_100": RL.bootstrap(rs, "e2e_recall_100"),
                "e2e_precision_100": RL.bootstrap(rs, "e2e_precision_100")}
        out["files"][key] = sorted(r["file"] for r in rows)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for g, v in out["groups"].items():
        for key, b in v.items():
            print(g, key, "n", b["videos"], "R", b["recall_50"]["p"], "e2e", b["e2e_recall"]["p"], b["e2e_recall"]["ci95_files"])


if __name__ == "__main__":
    main()
