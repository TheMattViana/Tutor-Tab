"""Metrics from the proposal (Section 6.1).

- Extraction: P/R/F1 over position events; correct = string AND fret match gold. Also per-field
  accuracy and F1 split by mention type (explicit vs relative).
- Grounding: played_time within 250 ms / 1 s of gold (mir_eval-style onset windows) + median error.
- Pitch check as a filter: precision/recall of `verified` against extraction correctness.

Pairing: a predicted event is paired with an unmatched gold event of the same video whose
utterance overlaps it (± SLACK s), greedily by time distance.

Usage: python -m tutortab.evaluate <system> [--grounded]
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLACK = 2.0


def is_position(e: dict) -> bool:
    return e.get("fret") is not None or e.get("string") is not None


def pair(gold: list[dict], pred: list[dict]) -> list[tuple[dict, dict]]:
    pairs, used = [], set()
    for p in sorted(pred, key=lambda e: e["utterance_start"]):
        best = None
        for i, g in enumerate(gold):
            if i in used:
                continue
            overlap = p["utterance_start"] <= g["utterance_end"] + SLACK and g["utterance_start"] <= p["utterance_end"] + SLACK
            if not overlap:
                continue
            d = abs(p["utterance_start"] - g["utterance_start"])
            # prefer a gold event with the same position when several overlap
            same = (p.get("string"), p.get("fret")) == (g.get("string"), g.get("fret"))
            key = (not same, d)
            if best is None or key < best[0]:
                best = (key, i)
        if best:
            used.add(best[1])
            pairs.append((gold[best[1]], p))
    return pairs


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "tp": tp, "pred": n_pred, "gold": n_gold}


def evaluate(gold_by_vid: dict[str, list], pred_by_vid: dict[str, list]) -> dict:
    tp = n_pred = n_gold = 0
    field_hits = {k: [0, 0] for k in ("string", "fret", "finger", "technique")}
    by_type = {"explicit": [0, 0, 0], "relative": [0, 0, 0]}  # tp, pred-paired, gold
    time_err, hit250, hit1000, n_ground = [], 0, 0, 0
    filt = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for vid, gold in gold_by_vid.items():
        g_pos = [g for g in gold if is_position(g) and not g.get("out_of_schema")]
        p_pos = [p for p in pred_by_vid.get(vid, []) if is_position(p)]
        n_gold += len(g_pos)
        n_pred += len(p_pos)
        for g in g_pos:
            by_type[g.get("reference", {}).get("kind", "explicit")][2] += 1
        for g, p in pair(g_pos, p_pos):
            correct = g.get("string") == p.get("string") and g.get("fret") == p.get("fret")
            tp += correct
            kind = g.get("reference", {}).get("kind", "explicit")
            by_type[kind][0] += correct
            by_type[kind][1] += 1
            for k in field_hits:
                if g.get(k) is not None:
                    field_hits[k][1] += 1
                    field_hits[k][0] += g.get(k) == p.get(k)
            if g.get("played_time") is not None and p.get("played_time") is not None:
                n_ground += 1
                err = abs(g["played_time"] - p["played_time"])
                time_err.append(err)
                hit250 += err <= 0.25
                hit1000 += err <= 1.0
            if p.get("verified") is not None:
                key = ("tp" if correct else "fp") if p["verified"] else ("fn" if correct else "tn")
                filt[key] += 1
    out = {"extraction": prf(tp, n_pred, n_gold),
           "per_field_accuracy": {k: round(h / n, 3) if n else None for k, (h, n) in field_hits.items()},
           "by_mention_type": {k: {"tp": v[0], "gold": v[2], "recall": round(v[0] / v[2], 3) if v[2] else None}
                               for k, v in by_type.items()}}
    if n_ground:
        out["grounding"] = {"n": n_ground, "within_250ms": round(hit250 / n_ground, 3),
                            "within_1s": round(hit1000 / n_ground, 3),
                            "median_error_s": round(statistics.median(time_err), 3)}
    if sum(filt.values()):
        fp, fn, tp_ = filt["fp"], filt["fn"], filt["tp"]
        out["pitch_filter"] = {**filt,
                               "precision_of_verified": round(tp_ / (tp_ + fp), 3) if tp_ + fp else None,
                               "recall_of_correct": round(tp_ / (tp_ + fn), 3) if tp_ + fn else None}
    return out


def load_dir(d: Path) -> dict[str, list]:
    return {p.stem: [json.loads(l) for l in p.read_text().splitlines() if l.strip()] for p in sorted(d.glob("*.jsonl"))}


def main() -> None:
    system = sys.argv[1]
    sub = "grounding" if "--grounded" in sys.argv else "extractions"
    gold = load_dir(ROOT / "annotations/gold")
    pred = load_dir(ROOT / "outputs" / sub / system)
    gold = {k: v for k, v in gold.items() if k in pred}
    res = evaluate(gold, pred)
    out = ROOT / "results" / f"{system}{'-grounded' if sub == 'grounding' else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"system": system, "videos": sorted(gold), **res}, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
