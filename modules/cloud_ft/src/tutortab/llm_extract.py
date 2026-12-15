"""RQ1 LLM extraction: zero-shot, few-shot, and few-shot + context (proposal Section 5).

The transcript is cut into ~75 s windows of numbered, timed lines. The model returns fingering
events as JSON (structured outputs). Positions are recorded AS SPOKEN; capo/tuning and ambiguity
are handled downstream by `rules.enrich` (context + candidates) and grounding.

  zeroshot     schema + rules only
  fewshot      + worked examples from annotations/fewshot/examples.json (fewshot-split videos only)
  fewshot_ctx  + the events already extracted from the previous ~60 s, so "same shape, up two"
               can be resolved and linked via `antecedent`

python -m tutortab.llm_extract zeroshot --from captions [--model claude-haiku-5-5] [ids...]
"""
import argparse
import json
from pathlib import Path

from .llm import cached_message, text_of
from .rules import enrich, words_from_caption_tsv, words_from_whisper

ROOT = Path(__file__).resolve().parents[2]
WINDOW_S = 75.0
CTX_S = 60.0
DEFAULT_MODEL = "claude-haiku-5-5"

SYSTEM = """You extract guitar fingering instructions from a guitar lesson transcript.

A FINGERING EVENT is a stretch of speech that names a position on the neck: a string and/or a
fret ("third fret of the B string", "open G", "fifth fret"), or a named chord ("an A minor chord").
Extract every one, in order. Rules:
- string: 1 = high E (thinnest) ... 6 = low E (thickest). Letter names: B=2, G=3, D=4, A=5.
  "high E"=1, "low E"=6. If the teacher says just "the E" and it is unclear which, string=null and
  string_form="bare_e". If they use an ordinal ("second string"), give the number as said and
  string_form="ordinal". "top"/"bottom" string: string as you read it, string_form="top_bottom".
  Otherwise string_form="named" (or null if no string is mentioned).
- fret: the number AS SPOKEN (if they count from a capo, do not add the capo). "open" = 0.
- finger: index/middle/ring/pinky/thumb if said ("third finger" = ring, "first finger" = index).
- technique: hammer-on, pull-off, slide, bend, vibrato, mute, or pick if clearly stated; else null.
- chord_name: e.g. "Am", "G", "F#m7", "Cadd9" when a chord is named; else null.
- kind: "explicit" if the position is fully stated; "relative" if it depends on an earlier one
  ("same thing but up two", "one fret higher", "same shape on the D"). For relative events, fill
  string/fret with the resolved position if you can work it out, else null.
- Speech-recognition errors are common ("be string" = B string, "Fred" = fret). Read through them.
- Self-corrections ("fifth, sorry, seventh fret"): keep the final value only.
- Talk about strumming patterns or rhythm counts: one event with out_of_schema=true.
- Do not invent events for positions that are only played, not said.
- line: the number of the line where the mention STARTS. quote: the exact words of the mention.
Lines marked (context) are earlier speech for reference only: never extract events from them."""

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["events"],
    "properties": {"events": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["line", "quote", "string", "string_form", "fret", "finger", "technique", "chord_name",
                     "kind", "antecedent", "out_of_schema"],
        "properties": {
            "line": {"type": "integer"},
            "quote": {"type": "string"},
            "string": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "string_form": {"anyOf": [{"type": "string", "enum": ["named", "ordinal", "bare_e", "top_bottom"]}, {"type": "null"}]},
            "fret": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "finger": {"anyOf": [{"type": "string", "enum": ["index", "middle", "ring", "pinky", "thumb"]}, {"type": "null"}]},
            "technique": {"anyOf": [{"type": "string", "enum": ["pick", "hammer-on", "pull-off", "slide", "bend", "vibrato", "mute"]}, {"type": "null"}]},
            "chord_name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "kind": {"type": "string", "enum": ["explicit", "relative"]},
            "antecedent": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "out_of_schema": {"type": "boolean"},
        }}}},
}


def lines_from_words(words: list[tuple[float, str]], max_words: int = 14) -> list[tuple[float, str]]:
    """Group timed words into short lines (≈ caption lines) so the model can cite line numbers."""
    lines, cur, t0 = [], [], None
    for t, w in words:
        if t0 is None:
            t0 = t
        cur.append(w)
        if len(cur) >= max_words or w.endswith((".", "?", "!")):
            lines.append((t0, " ".join(cur)))
            cur, t0 = [], None
    if cur:
        lines.append((t0, " ".join(cur)))
    return lines


def windows(lines: list[tuple[float, str]], window_s: float = WINDOW_S):
    """Yield (context_lines, target_line_indices) with ~window_s targets and ~20 s context."""
    i = 0
    while i < len(lines):
        t_start = lines[i][0]
        j = i
        while j < len(lines) and lines[j][0] < t_start + window_s:
            j += 1
        k = i
        while k > 0 and lines[k - 1][0] > t_start - 20:
            k -= 1
        yield list(range(k, i)), list(range(i, j))
        i = j


def load_fewshot() -> list[dict]:
    p = ROOT / "annotations/fewshot/examples.json"
    if not p.exists():
        raise SystemExit("few-shot systems need annotations/fewshot/examples.json (from split=fewshot videos)")
    return json.loads(p.read_text())


def render(lines, ctx_idx, tgt_idx) -> str:
    out = [f"L{k} [{lines[k][0]:.1f}s] (context) {lines[k][1]}" for k in ctx_idx]
    out += [f"L{k} [{lines[k][0]:.1f}s] {lines[k][1]}" for k in tgt_idx]
    return "\n".join(out)


def extract_video(vid: str, words, system: str, model: str, window_s: float = WINDOW_S,
                  effort: str | None = None, extra_system: str = "") -> list[dict]:
    lines = lines_from_words(words)
    sys_prompt = SYSTEM + extra_system
    if system in ("fewshot", "fewshot_ctx", "reference"):
        ex = load_fewshot()
        sys_prompt += "\n\nWorked examples (transcript window -> events):\n" + "\n\n".join(
            f"### Example {n + 1}\n{e['transcript']}\n-> {json.dumps({'events': e['events']})}" for n, e in enumerate(ex))
    events, usage = [], {"in": 0, "out": 0}
    output_config = {"format": {"type": "json_schema", "schema": SCHEMA}}
    if effort:
        output_config["effort"] = effort
    for ctx_idx, tgt_idx in windows(lines, window_s):
        user = "Transcript:\n" + render(lines, ctx_idx, tgt_idx)
        if system == "fewshot_ctx":
            t0 = lines[tgt_idx[0]][0]
            prev = [e for e in events if e["utterance_start"] >= t0 - CTX_S and (e.get("fret") is not None or e.get("chord"))]
            if prev:
                user = ("Events already extracted just before this window (use them to resolve relative "
                        "references; put their id in `antecedent`):\n" +
                        "\n".join(f"{e['event_id']}: string={e['string']} fret={e['fret']} "
                                  f"chord={(e.get('chord') or {}).get('name')} \"{e['text']}\"" for e in prev[-10:])
                        + "\n\n" + user)
        resp = cached_message(model, [{"role": "user", "content": user}], system=sys_prompt,
                              max_tokens=64000 if window_s > WINDOW_S else 16000, output_config=output_config)
        usage["in"] += resp["usage"]["input_tokens"]
        usage["out"] += resp["usage"]["output_tokens"]
        known_ids = {e["event_id"] for e in events}
        for ev in json.loads(text_of(resp))["events"]:
            k = ev["line"] if ev["line"] in tgt_idx else tgt_idx[0]
            t0 = lines[k][0]
            t1 = lines[k + 1][0] if k + 1 < len(lines) else t0 + 3
            events.append({
                "video_id": vid, "event_id": f"{vid}-{system[0]}{len(events):04d}",
                "utterance_start": round(t0, 2), "utterance_end": round(t1, 2), "text": ev["quote"],
                "string": ev["string"] if ev["string"] in range(1, 7) else None, "string_form": ev["string_form"],
                "fret": ev["fret"] if ev["fret"] is not None and 0 <= ev["fret"] <= 24 else None,
                "finger": ev["finger"], "technique": ev["technique"],
                "chord": {"name": ev["chord_name"], "shape": None} if ev["chord_name"] else None,
                # keep a link only if it names a real, earlier event (the model sometimes invents ids)
                "reference": {"kind": ev["kind"],
                              "antecedent": ev["antecedent"] if ev["antecedent"] in known_ids else None},
                "out_of_schema": ev["out_of_schema"],
                "played_time": None, "verified": None, "source": f"{system}-{resp.get('model', model)}",
            })
    print(f"  {vid}: {len(events)} events, tokens in={usage['in']} out={usage['out']}")
    return enrich(events, words)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=["zeroshot", "fewshot", "fewshot_ctx"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--from", dest="src", choices=["whisper", "captions"], default="whisper")
    ap.add_argument("--captions-dir", default=str(ROOT / "data/candidates/captions"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.src == "whisper":
        files = {p.stem: p for p in (ROOT / "data/transcripts/whisperx").glob("*.json")}
    else:
        files = {p.stem: p for p in Path(a.captions_dir).glob("*.tsv")}
    ids = a.ids or sorted(files)
    tag = a.system if a.model == DEFAULT_MODEL else f"{a.system}-{a.model.replace('claude-', '')}"
    out = ROOT / "outputs/extractions" / (tag if a.src == "whisper" else f"{tag}-captions")
    out.mkdir(parents=True, exist_ok=True)
    def run(vid: str) -> None:
        words = words_from_whisper(files[vid]) if a.src == "whisper" else words_from_caption_tsv(files[vid].read_text())
        evs = extract_video(vid, words, a.system, a.model)
        (out / f"{vid}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in evs))

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for f in [pool.submit(run, v) for v in ids]:
            f.result()


if __name__ == "__main__":
    main()
