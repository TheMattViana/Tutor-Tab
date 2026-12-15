"""CLOUD or LOCAL. Harvest tutorial candidates at scale and screen their captions.

Two steps, both resumable (state lives in data/candidates/videos.csv):

  list    Add candidate videos from YouTube searches and/or teaching-channel upload lists.
            python scripts/harvest.py list --search "eric clapton guitar lesson" --n 200 --tag clapton
            python scripts/harvest.py list --channel https://www.youtube.com/@MartyMusic --tag marty
  screen  Fetch English captions for unscreened candidates (paced), save them as timed TSV under
          data/candidates/captions/, and score how much position talk they contain.
            python scripts/harvest.py screen --limit 100 --sleep 6

Nothing here selects videos. Claude Code + the human pick from the ranked list.
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab.captions import parse_vtt, to_tsv  # noqa: E402
from tutortab.screen import LESSON_TITLE, screen  # noqa: E402

CAND = ROOT / "data/candidates/videos.csv"
CAPS = ROOT / "data/candidates/captions"
FIELDS = ["video_id", "url", "title", "channel", "duration_s", "view_count", "tag", "source",
          "lesson_title", "screened", "caption_kind", "fret", "string", "finger", "section",
          "position_per_min", "score", "error"]


def load() -> dict[str, dict]:
    if not CAND.exists():
        return {}
    with open(CAND, newline="") as f:
        return {r["video_id"]: r for r in csv.DictReader(f)}


def save(rows: dict[str, dict]) -> None:
    CAND.parent.mkdir(parents=True, exist_ok=True)
    tmp = CAND.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda r: (r["tag"], r["video_id"])):
            w.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(CAND)


def ytdlp_json(target: str) -> dict:
    res = subprocess.run(["yt-dlp", "--flat-playlist", "-J", "--no-warnings", target],
                         capture_output=True, text=True, timeout=600)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr else "yt-dlp failed")
    return json.loads(res.stdout)


def entries(d: dict):
    for e in d.get("entries") or []:
        if e.get("_type") == "playlist" or "entries" in e:  # channel tabs nest playlists
            yield from entries(e)
        elif e.get("id") and len(e["id"]) == 11:
            yield e


def cmd_list(a) -> None:
    rows = load()
    targets = [(f"ytsearch{a.n}:{q}", f"search:{q}") for q in a.search]
    targets += [(c.rstrip("/") + "/videos", f"channel:{c}") for c in a.channel]
    for target, source in targets:
        added = 0
        for e in entries(ytdlp_json(target)):
            if e["id"] in rows:
                continue
            title = e.get("title") or ""
            rows[e["id"]] = {
                "video_id": e["id"], "url": f"https://www.youtube.com/watch?v={e['id']}",
                "title": title, "channel": e.get("channel") or e.get("uploader") or "",
                "duration_s": int(e["duration"]) if e.get("duration") else "",
                "view_count": e.get("view_count") or "", "tag": a.tag, "source": source,
                "lesson_title": int(bool(LESSON_TITLE.search(title))), "screened": 0,
            }
            added += 1
        print(f"{source}: +{added}")
        save(rows)
    print(f"total candidates: {len(rows)}")


def fetch_captions(vid: str) -> tuple[str, str]:
    """Return (kind, vtt_text). kind: auto | manual | none. Tries original-language auto first."""
    attempts = [("auto", ["--write-auto-subs", "--sub-langs", "en-orig"]),
                ("manual", ["--write-subs", "--sub-langs", "en,en-US,en-GB"])]
    for kind, flags in attempts:
        with tempfile.TemporaryDirectory() as td:
            try:
                # --remote-components: yt-dlp's JS challenge solver (without it some requests hang or 403)
                res = subprocess.run(["yt-dlp", "--skip-download", "--no-warnings", "--remote-components", "ejs:github",
                                      *flags, "--sub-format", "vtt",
                                      "-o", f"{td}/%(id)s.%(ext)s", f"https://www.youtube.com/watch?v={vid}"],
                                     capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                raise RuntimeError("timeout") from None
            err = res.stderr or ""
            files = sorted(Path(td).glob(f"{vid}*.vtt"))
            if files:
                return kind, files[0].read_text(errors="replace")
            if "Sign in to confirm" in err:
                raise BlockedError("YouTube bot check (this IP is blocked; run screening from a home connection)")
            if "429" in err:
                raise RuntimeError("HTTP 429")
            if any(k in err for k in ("Video unavailable", "This video is not available", "Private video",
                                      "blocked it", "claimed content", "has been removed")):
                return "unavailable", ""
            if res.returncode != 0:
                raise RuntimeError(err.strip().splitlines()[-1][:200] if err.strip() else "yt-dlp failed")
    return "none", ""


class BlockedError(RuntimeError):
    pass


def cmd_screen(a) -> None:
    rows = load()
    queue = [r for r in rows.values() if r["screened"] in ("0", 0, "")
             and (not a.tag or r["tag"] == a.tag)
             and (a.include_non_lessons or str(r["lesson_title"]) == "1")]
    queue.sort(key=lambda r: -int(r["view_count"] or 0))
    if a.limit:
        queue = queue[: a.limit]
    print(f"screening {len(queue)} candidates")
    backoff = 60
    consecutive_errors = 0
    for i, r in enumerate(queue, 1):
        vid = r["video_id"]
        for attempt in range(3):
            try:
                kind, vtt = fetch_captions(vid)
                break
            except BlockedError as e:
                print(f"STOPPING: {e}")
                save(rows)
                sys.exit(2)
            except RuntimeError as e:
                if ("429" in str(e) or str(e) == "timeout") and attempt < 2:
                    print(f"  {e}, sleeping {backoff}s then retrying", flush=True)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 900)
                    continue
                kind, vtt = "error", ""
                r["error"] = str(e)[:200]
                break
            except Exception as e:  # noqa: BLE001
                kind, vtt = "error", ""
                r["error"] = str(e)[:200]
                break
        r["caption_kind"] = kind
        if vtt:
            lines = parse_vtt(vtt)
            CAPS.mkdir(parents=True, exist_ok=True)
            (CAPS / f"{vid}.tsv").write_text(to_tsv(lines))
            dur = float(r["duration_s"]) if r["duration_s"] else (lines[-1][0] if lines else None)
            r.update(screen(" ".join(s for _, s in lines), dur))
        r["screened"] = 1 if kind != "error" else 0
        consecutive_errors = consecutive_errors + 1 if kind == "error" else 0
        if consecutive_errors >= 5:
            print("STOPPING: 5 errors in a row, see the error column")
            save(rows)
            sys.exit(2)
        print(f"[{i}/{len(queue)}] {vid} {kind:6} score={r.get('score', '')} {r['title'][:60]}", flush=True)
        save(rows)
        backoff = max(60, backoff // 2)
        time.sleep(a.sleep)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--search", action="append", default=[])
    p.add_argument("--channel", action="append", default=[])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--tag", required=True)
    p = sub.add_parser("screen")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sleep", type=float, default=6)
    p.add_argument("--tag", default="")
    p.add_argument("--include-non-lessons", action="store_true")
    a = ap.parse_args()
    {"list": cmd_list, "screen": cmd_screen}[a.cmd](a)


if __name__ == "__main__":
    main()
