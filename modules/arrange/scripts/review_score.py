"""Score a human spot-check export from app/review/index.html.

    python3 scripts/review_score.py ~/Downloads/review_2026-11-13.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt(k: int, n: int) -> str:
    if n == 0:
        return "n/a (0 Yes/No)"
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%}  [95% CI {lo:.1%}-{hi:.1%}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.csv, newline="")) if r["answer"]]
    n = len(rows)
    yes = sum(r["answer"] == "yes" for r in rows)
    no = sum(r["answer"] == "no" for r in rows)
    ct = sum(r["answer"] == "cant_tell" for r in rows)
    print(f"answered: {n}")
    if n == 0:
        return
    print(f"Yes among Yes+No: {fmt(yes, yes + no)}")
    print(f"Can't tell: {ct}/{n} = {ct / n:.1%}")

    print("\nby video:")
    by = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        by[r["video_id"]][["yes", "no", "cant_tell"].index(r["answer"])] += 1
    print(f"  {'video_id':<14}{'yes':>5}{'no':>5}{'ct':>5}  yes share")
    for v, (y, nn, c) in sorted(by.items(), key=lambda kv: -sum(kv[1])):
        share = f"{y / (y + nn):.0%}" if y + nn else "-"
        print(f"  {v:<14}{y:>5}{nn:>5}{c:>5}  {share}")

    # Human verdict vs. whether the vision model picked the claimed position.
    print("\nhuman vs. model (model agrees = model's string/fret equals the claim), Yes/No only:")
    tab = defaultdict(int)
    for r in rows:
        if r["answer"] == "cant_tell" or not r["model_string"]:
            continue
        m = r["model_string"] == r["string"] and r["model_fret"] == r["fret"]
        tab[(r["answer"], m)] += 1
    print(f"  {'':<14}{'model=claim':>12}{'model!=claim':>14}")
    for a in ("yes", "no"):
        print(f"  human {a:<8}{tab[(a, True)]:>12}{tab[(a, False)]:>14}")
    agree = tab[("yes", True)] + tab[("no", False)]
    tot = sum(tab.values())
    print(f"  agreement: {fmt(agree, tot)}")
    mt = tab[("yes", True)] + tab[("no", True)]
    if mt:
        print(f"  precision of model=claim (human Yes): {fmt(tab[('yes', True)], mt)}")
    if tab[("no", True)] + tab[("no", False)]:
        print(f"  human No caught by model (model!=claim): {fmt(tab[('no', False)], tab[('no', True)] + tab[('no', False)])}")


if __name__ == "__main__":
    main()
