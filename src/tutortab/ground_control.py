"""Chance control for the pitch check: is `verified` better than luck?

For every position event, a control copy has all candidate pitches shifted by ±1-2 semitones (a
near miss: the hardest, most honest control), keeping the number and structure of candidates. The control is grounded with the
same lesson-level capo/tuning hypothesis as the real event. If the check works, real events verify
far more often than control events. Report both rates and their gap with every verified number.

python -m tutortab.ground_control <system>  -> results/control-<system>.json
"""
import json
import random
import sys
from pathlib import Path

from .ground import NoteIndex, choose_hypothesis, ground_events, load_notes

ROOT = Path(__file__).resolve().parents[2]


def control(events: list[dict], notes, rng: random.Random) -> tuple[list[dict], list[dict]]:
    pos = [e for e in events if e.get("fret") is not None and e.get("candidates")]
    hyp = choose_hypothesis(pos, NoteIndex(notes))
    real = ground_events(pos, notes, hypothesis=hyp)
    shifted = []
    for e in pos:
        k = rng.choice([-2, -1, 1, 2])
        shifted.append({**e, "candidates": [{**c, "midi": c["midi"] + k} for c in e["candidates"]]})
    return real, ground_events(shifted, notes, hypothesis=hyp)


def main() -> None:
    system = sys.argv[1]
    rng = random.Random(0)
    n = r_ok = c_ok = 0
    per_video = {}
    buckets = {}
    for f in sorted((ROOT / "outputs/extractions" / system).glob("*.jsonl")):
        notes_path = ROOT / "data/notes" / f"{f.stem}.csv"
        if not notes_path.exists():
            continue
        events = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        real, ctl = control(events, load_notes(notes_path), rng)
        a, b = sum(bool(e["verified"]) for e in real), sum(bool(e["verified"]) for e in ctl)
        for r, c in zip(real, ctl):
            k = (r.get("grounded") or {}).get("n_pitches", 0)
            key = "1" if k == 1 else "2" if k == 2 else "3-6" if k <= 6 else "7+"
            bk = buckets.setdefault(key, [0, 0, 0])
            bk[0] += 1
            bk[1] += bool(r["verified"])
            bk[2] += bool(c["verified"])
        per_video[f.stem] = {"n": len(real), "real": a, "control": b}
        n, r_ok, c_ok = n + len(real), r_ok + a, c_ok + b
    res = {"system": system, "position_events": n,
           "verified_real": round(r_ok / n, 3) if n else None,
           "verified_control": round(c_ok / n, 3) if n else None,
           "gap": round((r_ok - c_ok) / n, 3) if n else None,
           "by_candidate_pitches": {k: {"n": v[0], "real": round(v[1] / v[0], 3), "control": round(v[2] / v[0], 3)}
                                    for k, v in sorted(buckets.items())},
           "per_video": per_video}
    out = ROOT / "results" / f"control-{system}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"{system}: {n} position events | verified real {res['verified_real']:.0%} | "
          f"near-miss control {res['verified_control']:.0%} | gap {res['gap']:+.0%}")
    for k, v in res["by_candidate_pitches"].items():
        print(f"  {k:>4} candidate pitches: n={v['n']:4} real {v['real']:.0%} control {v['control']:.0%}")


if __name__ == "__main__":
    main()
