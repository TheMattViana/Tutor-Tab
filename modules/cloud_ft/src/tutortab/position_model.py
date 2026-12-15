"""RQ3: symbolic string-assignment models trained on silver labels (no audio needed).

Given a lesson's sequence of notes (pitch + time), predict the string of each. Models:
  lowest_fret   the rule tab software uses (pick the playable position with the lowest fret)
  pitch_prior   most common string for that pitch in training
  prior_fret    P(string | pitch) smoothed with a learned preference over fret regions
  viterbi       prior_fret + hand-movement costs between consecutive notes of a passage:
                fret jumps beyond a 4-fret hand span, plus string changes. Weights tuned on
                validation songs.

Train = data/silver/<system>.jsonl minus validation songs; test = held-out gold + ref lessons
(the same notes the audio CNN was tested on, see scripts/train_string_model.py).

python -m tutortab.position_model [system]  ->  results/rq3-context.json
"""
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPEN = {"standard": {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40},
        "half_step_down": {1: 63, 2: 58, 3: 54, 4: 49, 5: 44, 6: 39}}
MAX_FRET = 22
PASSAGE_GAP_S = 4.0
SPAN = 4


def playable(midi: int, tuning: str, capo: int) -> dict[int, int]:
    """string -> fret for every playable position."""
    o = OPEN.get(tuning, OPEN["standard"])
    return {s: midi - o[s] for s in range(1, 7) if capo <= midi - o[s] <= MAX_FRET}


def note_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        capo, tuning = r.get("hypothesis") or [0, "standard"]
        pos = playable(r["midi"], tuning, capo)
        if r["string"] in pos:
            out.append({**r, "capo": capo, "tuning": tuning, "pos": pos})
    return out


def test_rows(system: str) -> list[dict]:
    man = {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data/manifest.csv"))}
    rows = []
    for f in sorted((ROOT / "outputs/grounding" / system).glob("*.jsonl")):
        m = man.get(f.stem, {})
        if m.get("split") not in ("gold", "ref"):
            continue
        for line in f.read_text().splitlines():
            e = json.loads(line)
            g = e.get("grounded") or {}
            if e.get("verified") and e.get("fret") is not None and g.get("n_pitches", 99) <= 2:
                rows.append({"video_id": e["video_id"], "song_id": m.get("song_id", ""), "time": e["played_time"],
                             "midi": g["midi"], "string": g["string"], "fret": g["fret_abs"], "hypothesis": g.get("hypothesis"),
                             "category": m.get("category", "")})
    return rows


class Prior:
    def __init__(self, train: list[dict], alpha: float = 1.0, beta: float = 2.0):
        self.by_pitch = defaultdict(Counter)
        self.fret_pref = Counter()
        for r in train:
            self.by_pitch[r["midi"]][r["string"]] += 1
            self.fret_pref[min(r["fret"], 15)] += 1
        tot = sum(self.fret_pref.values())
        self.fret_logp = {f: math.log((self.fret_pref[f] + 1) / (tot + 16)) for f in range(16)}
        self.alpha, self.beta = alpha, beta

    def logp(self, r: dict) -> dict[int, float]:
        """log P(string | pitch) with add-alpha smoothing, plus beta * log P(fret region)."""
        c = self.by_pitch[r["midi"]]
        n = sum(c[s] for s in r["pos"])
        out = {s: math.log((c[s] + self.alpha) / (n + self.alpha * len(r["pos"]))) + self.beta * self.fret_logp[min(f, 15)]
               for s, f in r["pos"].items()}
        z = math.log(sum(math.exp(v) for v in out.values()))
        return {s: v - z for s, v in out.items()}


def lowest_fret(r):
    return min(r["pos"], key=lambda s: (r["pos"][s], -s))


def pitch_prior(prior: Prior):
    def f(r):
        c = prior.by_pitch[r["midi"]]
        cand = [s for s in r["pos"] if c[s]]
        return max(cand, key=lambda s: c[s]) if cand else lowest_fret(r)
    return f


def passages(rows: list[dict]) -> list[list[dict]]:
    by_vid = defaultdict(list)
    for r in rows:
        by_vid[r["video_id"]].append(r)
    out = []
    for rs in by_vid.values():
        rs.sort(key=lambda r: r["time"])
        cur = [rs[0]]
        for a, b in zip(rs, rs[1:]):
            if b["time"] - a["time"] > PASSAGE_GAP_S:
                out.append(cur)
                cur = []
            cur.append(b)
        out.append(cur)
    return out


def move_cost(f1: int, s1: int, f2: int, s2: int, lam: float, mu: float) -> float:
    # open strings don't pin the hand; otherwise cost grows once a jump exceeds the hand span
    if f1 == 0 or f2 == 0:
        jump = 0
    else:
        jump = max(0, abs(f1 - f2) - SPAN + 1)
    return lam * jump + mu * abs(s1 - s2) / 5


def viterbi(passage: list[dict], prior: Prior, lam: float, mu: float) -> list[int]:
    em = [prior.logp(r) for r in passage]
    best = [{s: (em[0][s], [s]) for s in em[0]}]
    for i in range(1, len(passage)):
        cur = {}
        for s, e in em[i].items():
            f = passage[i]["pos"][s]
            cand = [(score - move_cost(passage[i - 1]["pos"][ps], ps, f, s, lam, mu), path)
                    for ps, (score, path) in best[-1].items()]
            sc, path = max(cand, key=lambda x: x[0])
            cur[s] = (sc + e, path + [s])
        best.append(cur)
    return max(best[-1].values(), key=lambda x: x[0])[1]


def accuracy(rows, preds) -> float:
    return sum(p == r["string"] for r, p in zip(rows, preds)) / max(len(rows), 1)


def run_viterbi(rows, prior, lam, mu):
    order, preds = [], []
    for p in passages(rows):
        order += p
        preds += viterbi(p, prior, lam, mu)
    return order, preds


def main() -> None:
    system = sys.argv[1] if len(sys.argv) > 1 else "fewshot"
    silver = note_rows([json.loads(l) for l in (ROOT / f"data/silver/{system}.jsonl").read_text().splitlines() if l.strip()])
    test = note_rows(test_rows(system))
    songs = sorted({r["song_id"] for r in silver})
    random.Random(0).shuffle(songs)
    val_songs = set(songs[: max(1, len(songs) // 10)])
    train = [r for r in silver if r["song_id"] not in val_songs]
    val = [r for r in silver if r["song_id"] in val_songs]

    # tune prior smoothing and movement weights on validation songs only
    grid = []
    for beta in (0.0, 0.5, 1.0, 2.0):
        prior = Prior(train, beta=beta)
        for lam in (0.0, 0.25, 0.5, 1.0, 2.0):
            for mu in (0.0, 0.5, 1.0, 2.0):
                o, p = run_viterbi(val, prior, lam, mu)
                grid.append((accuracy(o, p), beta, lam, mu))
    va_acc, beta, lam, mu = max(grid)
    prior = Prior(train + val, beta=beta)    # refit on all training songs
    o, vit = run_viterbi(test, prior, lam, mu)
    prior_only = [max(prior.logp(r), key=prior.logp(r).get) for r in o]
    res = {
        "system": system, "train_notes": len(train) + len(val), "test_notes": len(test),
        "test_lessons": len({r["video_id"] for r in test}),
        "tuned_on_validation": {"beta_fret_pref": beta, "lambda_jump": lam, "mu_string_change": mu, "val_acc": round(va_acc, 3)},
        "test_acc": {
            "chance": round(sum(1 / len(r["pos"]) for r in o) / len(o), 3),
            "lowest_fret": round(accuracy(o, [lowest_fret(r) for r in o]), 3),
            "pitch_prior": round(accuracy(o, [pitch_prior(prior)(r) for r in o]), 3),
            "prior_fret": round(accuracy(o, prior_only), 3),
            "viterbi_context": round(accuracy(o, vit), 3),
        },
    }
    cnn = ROOT / "results/rq3-string.json"
    if cnn.exists():
        c = json.loads(cnn.read_text())
        res["audio_cnn"] = {"test_acc": c["test_acc"], "test_notes": c["test_examples"], "note": "same lessons; clips near file edges dropped"}
    by_cat = defaultdict(lambda: [0, 0])
    for r, p in zip(o, vit):
        by_cat[r.get("category", "?")][0] += p == r["string"]
        by_cat[r.get("category", "?")][1] += 1
    res["viterbi_by_category"] = {k: round(a / n, 3) for k, (a, n) in by_cat.items()}
    (ROOT / "results/rq3-context.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
