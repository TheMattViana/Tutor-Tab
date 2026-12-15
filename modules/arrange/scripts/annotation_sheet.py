"""Gold annotation sheets (spreadsheet in, gold JSONL out). See docs/ANNOTATION_GUIDE.md.

  export:  python scripts/annotation_sheet.py export <video_id> [--from whisper|captions] [--prefill SYSTEM]
           -> annotations/sheets/<video_id>.csv  (one row per transcript line, YouTube link at that time)
  import:  python scripts/annotation_sheet.py import <video_id>
           -> annotations/gold/<video_id>.jsonl  (run by the HUMAN on their own filled-in sheet)

Notation in the `events` column (several events separated by ';'):
    2:3            string 2 (B), fret 3            ?:5   fret 5, string not said
    e:3            bare "E" (high or low unclear)  o2:3  string said as an ordinal ("second string")
    2:3/r          + finger (i m r p t)            2:3>slide  + technique (pick hammer-on pull-off slide bend vibrato mute)
    [Am]           chord named                     ~2:5  relative reference, resolved ("same thing up two")
    ~?:?           relative, cannot be resolved    #     out-of-schema mention (strumming, rhythm)
    ...@223.4      when it is played (seconds); e.g. 2:3/r@223.4
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab.llm_extract import lines_from_words  # noqa: E402
from tutortab.rules import words_from_caption_tsv, words_from_whisper  # noqa: E402

SHEETS = ROOT / "annotations/sheets"
COLS = ["line", "time_s", "link", "text", "events", "notes"]
FINGER = {"i": "index", "m": "middle", "r": "ring", "p": "pinky", "t": "thumb"}
TECH = {"pick", "hammer-on", "pull-off", "slide", "bend", "vibrato", "mute"}
TOKEN = re.compile(
    r"^(?P<rel>~)?(?:(?P<chord>\[[^\]]+\])|(?P<oos>#)|(?P<form>o)?(?P<s>[1-6]|e|\?):(?P<f>\d{1,2}|\?))"
    r"(?:/(?P<fing>[imrpt]))?(?:>(?P<tech>[a-z-]+))?(?:@(?P<t>\d+(?:\.\d+)?))?$")


def to_notation(e: dict) -> str:
    if e.get("out_of_schema"):
        s = "#"
    elif e.get("chord"):
        s = f"[{e['chord']['name']}]"
    else:
        st = "e" if e.get("string_form") == "bare_e" else ("?" if e.get("string") is None else str(e["string"]))
        s = ("o" if e.get("string_form") == "ordinal" else "") + f"{st}:{'?' if e.get('fret') is None else e['fret']}"
        if e.get("finger"):
            s += "/" + e["finger"][0]
        if e.get("technique"):
            s += ">" + e["technique"]
    if (e.get("reference") or {}).get("kind") == "relative":
        s = "~" + s
    return s


def parse_events(cell: str) -> list[dict]:
    out = []
    for tok in [t.strip() for t in cell.split(";") if t.strip()]:
        m = TOKEN.match(tok.replace(" ", ""))
        if not m:
            raise ValueError(f"cannot read event '{tok}' (see docs/ANNOTATION_GUIDE.md)")
        if m["tech"] and m["tech"] not in TECH:
            raise ValueError(f"unknown technique '{m['tech']}' in '{tok}'")
        ev = {"string": None, "string_form": None, "fret": None, "finger": None, "technique": m["tech"],
              "chord": None, "out_of_schema": bool(m["oos"]),
              "reference": {"kind": "relative" if m["rel"] else "explicit", "antecedent": None},
              "played_time": float(m["t"]) if m["t"] else None}
        if m["chord"]:
            ev["chord"] = {"name": m["chord"][1:-1], "shape": None}
        elif m["s"]:
            if m["s"] == "e":
                ev["string_form"] = "bare_e"
            elif m["s"] != "?":
                ev["string"] = int(m["s"])
                ev["string_form"] = "ordinal" if m["form"] else "named"
            ev["fret"] = None if m["f"] == "?" else int(m["f"])
            ev["finger"] = FINGER.get(m["fing"]) if m["fing"] else None
        out.append(ev)
    return out


def export(vid: str, src: str, prefill: str | None) -> Path:
    if src == "whisper":
        words = words_from_whisper(ROOT / f"data/transcripts/whisperx/{vid}.json")
    else:
        words = words_from_caption_tsv((ROOT / f"data/candidates/captions/{vid}.tsv").read_text())
    lines = lines_from_words(words)
    pre = {}
    if prefill:
        for l in (ROOT / f"outputs/extractions/{prefill}/{vid}.jsonl").read_text().splitlines():
            e = json.loads(l)
            k = max(i for i, (t, _) in enumerate(lines) if t <= e["utterance_start"] + 0.01) if lines else 0
            pre.setdefault(k, []).append(to_notation(e))
    SHEETS.mkdir(parents=True, exist_ok=True)
    out = SHEETS / f"{vid}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for i, (t, text) in enumerate(lines):
            w.writerow([i, f"{t:.1f}", f"https://www.youtube.com/watch?v={vid}&t={max(int(t) - 2, 0)}s", text,
                        "; ".join(pre.get(i, [])), "PREFILLED: check every row" if prefill and i == 0 else ""])
    return out


def import_sheet(vid: str) -> Path:
    rows = list(csv.DictReader(open(SHEETS / f"{vid}.csv", newline="")))
    events, errors = [], []
    for i, r in enumerate(rows):
        t0 = float(r["time_s"])
        t1 = float(rows[i + 1]["time_s"]) if i + 1 < len(rows) else t0 + 3
        try:
            parsed = parse_events(r.get("events", ""))
        except ValueError as e:
            errors.append(f"line {r['line']}: {e}")
            continue
        for ev in parsed:
            events.append({"video_id": vid, "event_id": f"{vid}-g{len(events):04d}", "utterance_start": t0,
                           "utterance_end": t1, "text": r["text"], **ev, "verified": None, "source": "gold"})
    if errors:
        raise SystemExit("Fix these in the sheet, then import again:\n  " + "\n  ".join(errors))
    out = ROOT / f"annotations/gold/{vid}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(e) + "\n" for e in events))
    print(f"{vid}: {len(events)} gold events -> {out.relative_to(ROOT)}")
    return out


def main() -> None:
    cmd, vid = sys.argv[1], sys.argv[2]
    if cmd == "export":
        src = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else "whisper"
        prefill = sys.argv[sys.argv.index("--prefill") + 1] if "--prefill" in sys.argv else None
        print(export(vid, src, prefill))
    elif cmd == "import":
        import_sheet(vid)


if __name__ == "__main__":
    main()
