"""Verify a Colab result locally: score its exported dev notes with the laptop protocol (detection and end to end).

    $P scripts/cloud_import.py RESULTS_DIR [--op headline|f1_rule] [--name kong_s0] [--compare r6_cleanAB-s0@f1,...]

RESULTS_DIR is the `results/` folder copied back from Google Drive (results.json + dev_notes/<op>/<id>.csv).
For every dev item of the laptop's dev set (scripts/listen_eval_v2.py --split dev, env9.sh label round v3) the notes
are scored exactly as listen_eval_v2.py does (notes inside the spans +- 3 s windows; TL.detect_scores at fixed offset;
listen_e2e.e2e_file with the exported playing model), written to outputs/cloud_import/<name>.files.jsonl, and grouped
by scripts/listen_audit_table.py (time_fix_r9 grades). Prints the standing score (lesson_mean_A, end to end, +-50 ms),
its detection version (which Colab reports) and GuitarSet, next to the laptop detectors already scored on the same refs
(outputs/cache/listening/eval_v2/dev_lab3_*.files.jsonl in the source worktree). Nothing in the source worktree is
written; the source worktree is only read (labels, playing model, laptop scores).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from cloud_pack import ENV9, GH, setup  # noqa: E402


def read_csv_notes(f: Path) -> list[dict]:
    import csv
    out = []
    with open(f) as fh:
        for r in csv.DictReader(fh):
            t0, t1 = float(r["start_time_s"]), float(r["end_time_s"])
            out.append({"t": t0, "pitch": int(r["pitch_midi"]), "dur": t1 - t0,
                        "velocity": int(float(r.get("velocity") or 64))})
    return out


def summarize(files_jsonl: Path, fix: Path, AT) -> dict:
    letters = {v: r["grade"] for v, r in json.loads(fix.read_text())["videos"].items()}
    grade = {v: r.get("ceil50", 0) for v, r in json.loads(fix.read_text())["videos"].items()}
    t = AT.table(str(files_jsonl), grade, letters=letters)
    out = {}
    for det, o in t.items():
        g = lambda k, m: o.get(k, {}).get(m, {}).get("f1")  # noqa: E731
        out[det] = {"standing_e2e_mean_A": g("lesson_mean_A", "e2e_50"), "det_mean_A": g("lesson_mean_A", "det_50"),
                    "e2e_mean_AB": g("lesson_mean_AB", "e2e_50"), "det_mean_AB": g("lesson_mean_AB", "det_50"),
                    "guitarset_det": g("guitarset", "det_50"), "guitarset_e2e": g("guitarset", "e2e_50"),
                    "pooled_A_videos": o.get("pooled_A", {}).get("videos")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--op", default="headline", help="operating point folder under dev_notes/")
    ap.add_argument("--name")
    ap.add_argument("--source-root", default=str(GH / "gta-mix"))
    ap.add_argument("--compare", default="", help="laptop detector names in eval_v2/dev_lab3_<name>.files.jsonl "
                                                   "(default: every one found)")
    ap.add_argument("--allow-missing", action="store_true", help="score even if some dev items have no notes")
    a = ap.parse_args()
    res = Path(a.results).resolve()
    rj = json.loads((res / "results.json").read_text())
    name = a.name or f"cloud_{rj.get('init')}_s{rj.get('seed')}_{a.op}"
    det = f"{name}"
    out_dir = HERE / "outputs/cloud_import"
    out_dir.mkdir(parents=True, exist_ok=True)
    TL, EV, ld = setup(Path(a.source_root).resolve())
    import listen_audit_table as AT
    import listen_e2e as E
    import listen_stems as LS
    gs, sc = EV.split_items("dev")
    items = gs + sc
    nd = res / "dev_notes" / a.op
    missing = [it["id"] for it in items if not (nd / f"{it['id']}.csv").exists()]
    extra = sorted({f.stem for f in nd.glob("*.csv")} - {it["id"] for it in items})
    print(f"{len(items)} laptop dev items; {len(items) - len(missing)} with Colab notes; missing {len(missing)}; "
          f"not in laptop dev {len(extra)}")
    if missing and not a.allow_missing:
        raise SystemExit(f"Colab notes missing for {missing[:10]} (pack built from a different dev set?)")
    reg = TL.registry()
    pool = E.Pool(cnn_tag="mix")
    fj = out_dir / f"{det}.files.jsonl"
    fj.write_text("")
    with open(fj, "a") as fh:
        for it in items:
            f = nd / f"{it['id']}.csv"
            if not f.exists():
                continue
            notes = read_csv_notes(f)
            if it["kind"] == "screen":
                notes = TL.notes_in_windows(notes, TL.merged_windows(it["spans"], 3.0))
            d = TL.detect_scores([it], {it["id"]: notes}, ref_fn=TL.ref_tab)[0]
            e = E.e2e_file(pool, LS.stem_item(it, "mix"), notes, TL.ref_tab, tol100=True)
            r = reg.get(it["id"], {})
            fh.write(json.dumps({
                "det": det, "stem": "mix", "ref": "raw", "file": it["id"],
                "channel": "guitarset" if it["kind"] == "guitarset" else r.get("channel", it["channel"]),
                "style": "guitarset" if it["kind"] == "guitarset" else (r.get("style") or "unknown"),
                "recall_50ms": d["recall_50ms"], "precision_50ms": d["precision_50ms"],
                "recall_100ms": d["recall_100ms"], "precision_100ms": d["precision_100ms"],
                "e2e_recall": e["e2e_recall"], "e2e_precision": e["e2e_precision"],
                "e2e_recall_100": e["e2e_recall_100"], "e2e_precision_100": e["e2e_precision_100"]}) + "\n")
    # per-file parity: Colab's detection counts vs the laptop's on the same notes (must be identical)
    colab_files = rj["operating_points"].get(a.op, {}).get("files", {})
    diff = []
    for l in fj.read_text().splitlines():
        r = json.loads(l)
        c = colab_files.get(r["file"])
        if c is None:
            continue
        mine = {"recall": [r["recall_50ms"]["k"], r["recall_50ms"]["n"]],
                "precision": [(r["precision_50ms"] or {}).get("k", 0), (r["precision_50ms"] or {}).get("n", 0)]}
        if mine != {"recall": c["recall"], "precision": c["precision"]}:
            diff.append((r["file"], c, mine))
    print(f"per-file detection parity: {len(colab_files) - len(diff)}/{len(colab_files)} files identical"
          + (f"; differing: {diff[:5]}" if diff else ""))
    fix = Path(os.environ["LISTEN_TIME_FIX"]).resolve()
    ours = summarize(fj, fix, AT)[det]
    colab = rj["operating_points"].get(a.op, {})
    ev = Path(a.source_root) / "outputs/cache/listening/eval_v2"
    names = [n for n in a.compare.split(",") if n] or sorted(p.name[len("dev_lab3_"):-len(".files.jsonl")]
                                                            for p in ev.glob("dev_lab3_*.files.jsonl"))
    laptop = {}
    for n in names:
        p = ev / f"dev_lab3_{n}.files.jsonl"
        if p.exists():
            laptop.update(summarize(p, fix, AT))
    report = {"cloud": {"name": det, "op": a.op, "onset_thr": colab.get("onset_thr"), "frame_thr": colab.get("frame_thr"),
                        "local": ours, "colab_det_mean_A": colab.get("headline_det_mean_A"),
                        "colab_vs_local_det_gap": (None if ours["det_mean_A"] is None or colab.get("headline_det_mean_A") is None
                                                   else round(colab["headline_det_mean_A"] - ours["det_mean_A"], 4)),
                        "results_json": {k: rj.get(k) for k in ("init", "seed", "steps", "train_hours", "gpu", "stopped")}},
              "laptop": laptop, "parity_differing_files": [d[0] for d in diff], "label_env": ENV9["LISTEN_TIME_FIX"], "dev_items": len(items), "missing": missing}
    (out_dir / f"{det}.report.json").write_text(json.dumps(report, indent=1))
    f = lambda x: "-" if x is None else f"{x:.4f}"  # noqa: E731
    print(f"\n{'detector':34s} | standing (e2e mean_A) | det mean_A | e2e mean_AB | GS det")
    for n, r in [(det + "  [Colab]", ours)] + sorted(laptop.items(), key=lambda kv: -(kv[1]["standing_e2e_mean_A"] or 0)):
        print(f"{n:34s} | {f(r['standing_e2e_mean_A']):>21s} | {f(r['det_mean_A']):>10s} | {f(r['e2e_mean_AB']):>11s} | "
              f"{f(r['guitarset_det'])}")
    print(f"\nColab's own det mean_A {f(colab.get('headline_det_mean_A'))} vs local {f(ours['det_mean_A'])} "
          f"(should agree to rounding; a gap means the pack and the laptop disagree on items or labels)")
    print(f"report -> {out_dir / (det + '.report.json')}")


if __name__ == "__main__":
    main()
