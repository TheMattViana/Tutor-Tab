"""RQ3 distillation: does adding dense local-video string labels to training help the audio CNN?

Runs (scripts/train_string_model.py, same epochs and seeds; test = the 266 held-out notes of
`scripts/rq3_video_vs_audio.py export`):
  A  silver only                                   --tag A-s<seed>
  B  silver + kept video labels (weight 1)         --tag B-s<seed>  --extra 'data/video_labels/*.jsonl'
  C  kept video labels only                        --tag C-s<seed>  --extra ... --no-silver
  D  silver + video labels with confidence >= 0.4  --tag D-s<seed>  --extra ... --extra-select all
     at loss weight 0.5                                             --extra-min-conf 0.4 --extra-weight 0.5

  python scripts/rq3_video_distill.py commands [--seeds 0,1,2]   # print the training commands
  python scripts/rq3_video_distill.py summarize                  # results/rq3-string-*.json -> results/rq3-video-distill.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from rq3_video_vs_audio import mcnemar_exact, stat  # noqa: E402

AUDIO = ROOT.parent / "gta-features/data/audio"
EXTRA = "data/video_labels/*.jsonl"
CONDITIONS = {
    "A": "silver only",
    "B": "silver + kept video labels (weight 1)",
    "C": "kept video labels only",
    "D": "silver + video labels with confidence >= 0.4 (weight 0.5)",
}
ARGS = {
    "A": [],
    "B": ["--extra", EXTRA],
    "C": ["--extra", EXTRA, "--no-silver"],
    "D": ["--extra", EXTRA, "--extra-select", "all", "--extra-min-conf", "0.4", "--extra-weight", "0.5"],
}


def commands(a) -> None:
    py = "/Users/mmv5513/Documents/GitHub/Guitar-Transcript-App/.venv/bin/python"
    for s in a.seeds.split(","):
        for c in a.conditions.split(","):
            print(" ".join([py, "scripts/train_string_model.py", "--root", str(ROOT), "--audio-dir", str(AUDIO),
                            "--feature-cache", "outputs/cache/rq3_features", "--seed", s, "--tag", f"{c}-s{s}"]
                           + [f"'{x}'" if "*" in x else x for x in ARGS[c]]))


def key(p):
    return (p["video_id"], round(p["time"], 3), int(p["midi"]), int(p["string"]))


def summarize(a) -> None:
    test = [json.loads(l) for l in open(ROOT / "results/rq3-test-notes.jsonl")]
    test_keys = list(range(len(test)))   # notes are aligned by position (same build order); keys checked below
    saved_ok = {i: n["cnn_pred"] == n["string"] for i, n in enumerate(test)}
    runs = {}
    for f in sorted((ROOT / "results").glob("rq3-string-*-s*.json")):
        r = json.loads(f.read_text())
        if [key(p) for p in r["test_predictions"]] != [key(n) for n in test]:
            sys.exit(f"{f.name}: test notes differ from results/rq3-test-notes.jsonl")
        runs[r["tag"]] = (r, dict(enumerate(r["test_predictions"])))
    out = {"question": "Does adding dense local-video string labels (tutortab.video_position) to training improve the audio string CNN?",
           "test": "266 held-out notes (gold + ref lessons) of scripts/rq3_video_vs_audio.py export; label = grounded string",
           "saved_checkpoint": stat(sum(saved_ok.values()), len(saved_ok)),
           "conditions": CONDITIONS, "runs": {}, "by_condition": {}, "paired": {}}
    for tag, (r, preds) in sorted(runs.items()):
        ok = [preds[k]["pred"] == preds[k]["string"] for k in test_keys]
        byn = collections.defaultdict(list)
        for k, o in zip(test_keys, ok):
            byn[preds[k]["n_valid"]].append(o)
        out["runs"][tag] = {"test": stat(sum(ok), len(ok)), "best_val_acc": r["best_val_acc"],
                            "test_by_valid_strings": {str(n): stat(sum(v), len(v)) for n, v in sorted(byn.items())},
                            "train_labels_by_source": r["train_labels_by_source"],
                            "train_examples_by_source": r["train_examples_by_source"],
                            "extra_label_stats": r.get("extra_label_stats"), "seconds": r["seconds"],
                            "baselines": r["baselines"]}
    by_c = collections.defaultdict(list)
    for tag, v in out["runs"].items():
        by_c[tag.split("-")[0]].append(v["test"]["acc"])
    for c, accs in sorted(by_c.items()):
        out["by_condition"][c] = {"seeds": len(accs), "accs": accs, "mean": round(sum(accs) / len(accs), 4),
                                  "min": min(accs), "max": max(accs)}

    def paired(t1, t2):
        p1, p2 = runs[t1][1], runs[t2][1]
        o1 = [p1[k]["pred"] == p1[k]["string"] for k in test_keys]
        o2 = [p2[k]["pred"] == p2[k]["string"] for k in test_keys]
        b = sum(x and not y for x, y in zip(o1, o2))
        c = sum(y and not x for x, y in zip(o1, o2))
        return {"only_" + t1: b, "only_" + t2: c, "both_right": sum(x and y for x, y in zip(o1, o2)),
                "both_wrong": sum(not x and not y for x, y in zip(o1, o2)), "mcnemar_exact_p": round(mcnemar_exact(b, c), 4)}

    for s in sorted({t.split("-s")[1] for t in runs}):
        for c in ("B", "C", "D"):
            if f"A-s{s}" in runs and f"{c}-s{s}" in runs:
                out["paired"][f"{c}-s{s} vs A-s{s}"] = paired(f"A-s{s}", f"{c}-s{s}")
    # pooled over seeds: each note counted once per seed pair
    for c in ("B", "C", "D"):
        b = cc = 0
        pairs = [k for k in out["paired"] if k.startswith(c + "-")]
        for k in pairs:
            d = out["paired"][k]
            b += [v for kk, v in d.items() if kk.startswith("only_A")][0]
            cc += [v for kk, v in d.items() if kk.startswith("only_" + c)][0]
        if pairs:
            out["paired"][f"{c} vs A, summed over {len(pairs)} seed pair(s)"] = {
                "only_A": b, "only_" + c: cc, "note": "discordant counts summed over seeds; not independent, no p-value"}
    dst = ROOT / "results/rq3-video-distill.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"saved checkpoint: {out['saved_checkpoint']}")
    for tag, v in out["runs"].items():
        t = v["test"]
        print(f"  {tag:7s} {t['acc']:.3f} ({t['k']}/{t['n']}, CI {t['ci95'][0]}-{t['ci95'][1]}) val {v['best_val_acc']} "
              f"labels {v['train_labels_by_source']}")
    for k, v in out["paired"].items():
        print(" ", k, v)
    print("wrote", dst.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["commands", "summarize"])
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--conditions", default="A,B,C,D")
    a = ap.parse_args()
    {"commands": commands, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
