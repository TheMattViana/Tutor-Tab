"""Descriptive summary of extraction + grounding outputs (works before gold labels exist).

For each system: events per tutorial-hour, position/chord counts, and the share of checkable
events the pitch check verifies, overall and by manifest category. Gold-based scores come from
`tutortab.evaluate` once annotations/gold/ is filled.

python -m tutortab.summary  ->  results/summary.md
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    man = {r["video_id"]: r for r in csv.DictReader(open(ROOT / "data/manifest.csv"))}
    rows = []
    for sysdir in sorted((ROOT / "outputs/grounding").glob("*")):
        files = sorted(sysdir.glob("*.jsonl"))
        if not files:
            continue
        hours = sum(float(man.get(f.stem, {}).get("duration_s") or 0) for f in files) / 3600
        agg = defaultdict(lambda: [0, 0])  # category -> [verified, checkable]
        n = pos = chords = 0
        for f in files:
            cat = man.get(f.stem, {}).get("category", "?")
            for line in f.read_text().splitlines():
                e = json.loads(line)
                n += 1
                pos += e.get("fret") is not None
                chords += bool(e.get("chord"))
                if e.get("verified") is not None:
                    for k in (cat, "all"):
                        agg[k][1] += 1
                        agg[k][0] += bool(e["verified"])
        v, c = agg["all"]
        rows.append((sysdir.name, len(files), hours, n, pos, chords, v, c,
                     {k: f"{a}/{b} ({a / b:.0%})" for k, (a, b) in agg.items() if k != "all" and b}))
    lines = ["# Extraction + grounding summary", "",
             "Verified = the pitch check found the stated note/chord being played near the utterance.", "",
             "| system | videos | hours | events | events/h | positions | chords | verified | by category |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, nv, h, n, pos, ch, v, c, bycat in rows:
        lines.append(f"| {name} | {nv} | {h:.1f} | {n} | {n / h:.0f} | {pos} | {ch} | "
                     f"{v}/{c} ({v / c:.0%}) | {'; '.join(f'{k} {x}' for k, x in sorted(bycat.items()))} |"
                     if h and c else f"| {name} | {nv} | {h:.1f} | {n} | - | {pos} | {ch} | - | - |")
    out = ROOT / "results/summary.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
