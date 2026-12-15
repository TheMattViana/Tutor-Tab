"""Make the fixed evaluation split `data/eval/split.json` (by song and by channel). Run once; never change it.

    python scripts/make_split.py --ee <ee.tsv> --tk <tk.txt> [--check]

The rule (also written into the file):
 1. TEST, fixed: every gold and ref lesson (this includes the 8 lessons of the 266 held-out RQ3 notes).
 2. TEST, unseen channel: every channel holding a gold/ref lesson that has <= 3 tutorials goes to test whole.
 3. TEST "real playing", unseen channel: every Erik Eklund video (ids from --ee).
 4. Small channels (1-2 tutorials, no gold/ref lesson) are ranked by sha256(SEED + ":channel:" + name);
    the first 5 are unseen-channel TEST, the next 3 unseen-channel DEV.
 5. GuitarZero2Hero: its songs not yet assigned, ranked by sha256(SEED + ":gz2h:" + song_id):
    first 12 songs TEST, next 8 DEV.
 6. Three Kings of Blues (ids from --tk; no song ids): videos are grouped by song with a title rule
    (a known song name in the title, else the video alone), groups ranked by sha256(SEED + ":tk:" + group);
    groups are taken in order until >= 15% of the TK videos are TEST.
 7. Song closure: a song with any test video is test everywhere (also its originals and tutorials on other
    channels); then the same for dev. Test wins over dev, dev over train. Everything else is TRAIN.
 8. Manifest rows whose title names a TK/EE song are tied to that song's side (title rule, printed).

The file also lists, for every checkpoint present today, which videos it saw in training, so a test or
dev video a checkpoint saw is visible as contamination.
"""
import argparse
import csv
import glob
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
SEED = "tutortab-eval-v1-2026-11-17"
N_SMALL_TEST, N_SMALL_DEV = 5, 3
N_GZ_TEST, N_GZ_DEV = 12, 8
TK_TEST_SHARE = 0.15
# song names that recur across Three Kings of Blues titles (grouping only; selection is by hash)
TK_SONG_NAMES = ["chains and things", "crosscut saw", "overall junction", "thrill is gone", "b.b. king masterclass",
                 "sweet little angel", "hide away", "sweet home chicago", "everyday i have the blues",
                 "born under a bad sign", "have you ever loved a woman", "kansas city", "the sky is crying",
                 "sky is crying", "you know that you love me", "san ho zay", "side tracked"]


def h(*parts) -> str:
    return hashlib.sha256(":".join([SEED, *parts]).encode()).hexdigest()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", " ", s.lower()).strip()


def tk_group(title: str, vid: str) -> str:
    t = norm(title).replace("b.b ", "b.b. ").replace("bb king", "b.b. king")
    for name in TK_SONG_NAMES:
        if name in t:
            return "sky is crying" if name == "the sky is crying" else name
    return "video:" + vid


def read_ids_tsv(path: str) -> list[tuple[str, str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        f = line.split("\\t")            # fields are separated by a literal backslash-t
        out.append((f[0].strip(), f[-1].strip()))
    return out


def read_ids_pipe(path: str) -> list[tuple[str, str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            f = line.split("|")
            out.append((f[0].strip(), f[-1].strip()))
    return out


def silver_lessons(root: Path) -> set[str]:
    f = root / "data/silver/fewshot.jsonl"
    return {json.loads(l)["video_id"] for l in f.read_text().splitlines() if l.strip()} if f.exists() else set()


def video_label_lessons(root: Path, mode: str) -> set[str]:
    out = set()
    for f in glob.glob(str(root / "data/video_labels/*.jsonl")):
        if Path(f).name.startswith(("_", ".")):
            continue
        for l in Path(f).read_text().splitlines():
            if not l.strip():
                continue
            e = json.loads(l)
            if e.get("string") is None:
                continue
            if (mode == "keep" and e.get("keep")) or (mode == "conf04" and float(e.get("confidence", 0)) >= 0.4):
                out.add(e["video_id"])
                break
    return out


def checkpoints() -> dict:
    feats, video = GH / "gta-features", GH / "gta-video"
    sil_f, sil_v = silver_lessons(feats), silver_lessons(video)
    vl_keep, vl_04 = video_label_lessons(video, "keep"), video_label_lessons(video, "conf04")
    ck = {
        "gta-features/models/string_cnn.pt": {
            "what": "audio string CNN v1 (results/rq3-string.json, 57.5% on the 266 notes); same file as gta-video/models/string_cnn.pt",
            "trained_on": "silver fewshot labels (spoken positions verified by pitch), all silver lessons (10% of songs used for checkpoint selection)",
            "videos": sorted(sil_f)},
        "gta-video/models/string_cnn-A-s{0,1,2}.pt": {"what": "silver only, 3 seeds", "trained_on": "silver", "videos": sorted(sil_v)},
        "gta-video/models/string_cnn-B-s{0,1,2}.pt": {"what": "silver + kept video labels (67.3% mean)",
                                                      "trained_on": "silver + data/video_labels keep", "videos": sorted(sil_v | vl_keep)},
        "gta-video/models/string_cnn-C-s0.pt": {"what": "kept video labels only (silver used for validation)",
                                                "trained_on": "video_labels keep; silver for checkpoint selection", "videos": sorted(sil_v | vl_keep)},
        "gta-video/models/string_cnn-D-s0.pt": {"what": "silver + video labels conf >= 0.4 at weight 0.5",
                                                "trained_on": "silver + video_labels conf>=0.4", "videos": sorted(sil_v | vl_04)},
        "basic_pitch (pretrained, Spotify)": {"what": "note detector", "trained_on": "external data; none of ours", "videos": []},
    }
    return ck


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ee", required=True)
    ap.add_argument("--tk", required=True)
    ap.add_argument("--out", default=str(ROOT / "data/eval/split.json"))
    ap.add_argument("--check", action="store_true", help="recompute and compare with the existing file; write nothing")
    a = ap.parse_args()

    man = list(csv.DictReader(open(ROOT / "data/manifest.csv")))
    songs = {r["song_id"]: r for r in csv.DictReader(open(ROOT / "data/songs.csv"))}
    ee = read_ids_tsv(a.ee)
    tk = read_ids_pipe(a.tk)
    man_ids = {r["video_id"] for r in man}
    assert not man_ids & {i for i, _ in ee + tk}, "EE/TK ids already in the manifest: handle explicitly"

    # unit table: video -> (song key, channel)
    vids = {}
    for r in man:
        vids[r["video_id"]] = {"song": r["song_id"], "channel": r["channel"] or "(original)", "kind": r["kind"],
                               "source": "manifest", "manifest_split": r["split"], "title": r["title"]}
    for i, t in ee:
        vids[i] = {"song": "ee:video:" + i, "channel": "Erik Eklund", "kind": "tutorial", "source": "ee", "title": t}
    for i, t in tk:
        vids[i] = {"song": "tk:" + tk_group(t, i), "channel": "Three Kings of Blues", "kind": "tutorial", "source": "tk", "title": t}

    # rule 8: tie TK/EE groups to manifest songs named in their titles
    ties = []
    for vid, v in vids.items():
        if v["source"] == "manifest":
            continue
        t = norm(v["title"])
        for sid, s in songs.items():
            st = norm(s.get("title", ""))
            if len(st) >= 8 and re.search(r"\b" + re.escape(st) + r"\b", t):
                ties.append((vid, v["song"], sid))
    # union song keys (manifest song id wins as the name)
    alias = {}
    for vid, key, sid in ties:
        alias[key] = sid
    for v in vids.values():
        v["song"] = alias.get(v["song"], v["song"])

    side, why = {}, {}

    def assign(vid, s, reason):
        if vid not in side:
            side[vid], why[vid] = s, reason

    # 1. gold/ref
    for r in man:
        if r["split"] in {"gold", "ref"}:
            assign(r["video_id"], "test", "gold/ref lesson (fixed)")
    # 2. channels of gold/ref with <= 3 tutorials
    tut_by_ch = defaultdict(list)
    for r in man:
        if r["kind"] == "tutorial":
            tut_by_ch[r["channel"]].append(r)
    gr_channels = {r["channel"] for r in man if r["split"] in {"gold", "ref"}}
    small_gr = sorted(c for c in gr_channels if len(tut_by_ch[c]) <= 3)
    for c in small_gr:
        for r in tut_by_ch[c]:
            assign(r["video_id"], "test", f"unseen channel (holds a gold/ref lesson): {c}")
    # 3. Erik Eklund
    for i, _ in ee:
        assign(i, "test", "Erik Eklund: real playing, unseen channel")
    # 4. small channels
    small = sorted((c for c, rs in tut_by_ch.items() if 1 <= len(rs) <= 2 and c not in gr_channels and c),
                   key=lambda c: h("channel", c))
    small_test, small_dev = small[:N_SMALL_TEST], small[N_SMALL_TEST:N_SMALL_TEST + N_SMALL_DEV]
    for c in small_test:
        for r in tut_by_ch[c]:
            assign(r["video_id"], "test", f"unseen channel (seeded pick of small channels): {c}")
    for c in small_dev:
        for r in tut_by_ch[c]:
            assign(r["video_id"], "dev", f"unseen channel, dev (seeded pick of small channels): {c}")
    # 5. GuitarZero2Hero songs
    gz = [r for r in man if r["channel"] == "GuitarZero2Hero"]
    taken_songs = {vids[v]["song"] for v in side}
    gz_songs = sorted({r["song_id"] for r in gz if r["song_id"] not in taken_songs}, key=lambda s: h("gz2h", s))
    gz_test, gz_dev = gz_songs[:N_GZ_TEST], gz_songs[N_GZ_TEST:N_GZ_TEST + N_GZ_DEV]
    for r in gz:
        if r["song_id"] in gz_test:
            assign(r["video_id"], "test", "GuitarZero2Hero held-out song (seeded)")
        elif r["song_id"] in gz_dev:
            assign(r["video_id"], "dev", "GuitarZero2Hero dev song (seeded)")
    # 6. Three Kings of Blues
    tk_groups = defaultdict(list)
    for i, _ in tk:
        tk_groups[vids[i]["song"]].append(i)
    order = sorted(tk_groups, key=lambda g: h("tk", g))
    n_tk_test = 0
    tk_test_groups = []
    for g in order:
        if n_tk_test >= TK_TEST_SHARE * len(tk):
            break
        tk_test_groups.append(g)
        for i in tk_groups[g]:
            assign(i, "test", "Three Kings of Blues held-out song group (seeded)")
        n_tk_test += len(tk_groups[g])
    # 7. song closure (test, then dev), then train
    for s_name in ("test", "dev"):
        songs_on = {vids[v]["song"] for v, s in side.items() if s == s_name}
        for vid, v in vids.items():
            if v["song"] in songs_on and side.get(vid) != s_name and not (s_name == "dev" and side.get(vid) == "test"):
                prev = side.get(vid)
                side[vid] = s_name
                why[vid] = f"song closure: song {v['song']} is {s_name}" + (f" (overrides {prev}: {why[vid]})" if prev else "")
    for vid in vids:
        assign(vid, "train", "default")

    # checks
    by_song = defaultdict(set)
    for vid, s in side.items():
        by_song[vids[vid]["song"]].add(s)
    leaks = {k: sorted(v) for k, v in by_song.items() if len(v) > 1}
    assert not leaks, f"song on two sides: {leaks}"
    rq3 = {json.loads(l)["video_id"] for l in open(ROOT / "results/rq3-test-notes.jsonl")}
    assert all(side[v] == "test" for v in rq3)
    assert all(side[i] == "test" for i, _ in ee)

    ck = checkpoints()
    contamination = {}
    for name, info in ck.items():
        seen = set(info["videos"])
        contamination[name] = {s: sorted(v for v in seen if side.get(v) == s) for s in ("test", "dev")}

    counts = defaultdict(Counter)
    for vid, s in side.items():
        counts[vids[vid]["channel"]][s] += 1
    split = {
        "version": 1, "created": "2026-11-17", "seed": SEED, "frozen": True,
        "rule": __doc__.split("The rule (also written into the file):")[1].split("The file also lists")[0].strip(),
        "parameters": {"small_channel_test": N_SMALL_TEST, "small_channel_dev": N_SMALL_DEV, "gz2h_test_songs": N_GZ_TEST,
                       "gz2h_dev_songs": N_GZ_DEV, "tk_test_share": TK_TEST_SHARE, "tk_song_names": TK_SONG_NAMES},
        "sources": {"manifest": "data/manifest.csv", "ee": "data/eval/sources/erik_eklund.tsv (id\\\\t...\\\\ttitle, literal backslash-t)",
                    "tk": "data/eval/sources/three_kings.txt (id|duration|title)", "reproduce": "python scripts/make_split.py --ee data/eval/sources/erik_eklund.tsv --tk data/eval/sources/three_kings.txt --check"},
        "test": sorted(v for v, s in side.items() if s == "test"),
        "dev": sorted(v for v, s in side.items() if s == "dev"),
        "train": sorted(v for v, s in side.items() if s == "train"),
        "videos": {v: {"side": side[v], "why": why[v], "song": vids[v]["song"], "channel": vids[v]["channel"],
                       "kind": vids[v]["kind"], "source": vids[v]["source"]} for v in sorted(side)},
        "unseen_channels": {"test": small_gr + small_test + ["Erik Eklund"], "dev": small_dev},
        "gz2h_songs": {"test": gz_test, "dev": gz_dev},
        "tk_test_groups": tk_test_groups,
        "title_ties": [{"video": v, "group": k, "song_id": s} for v, k, s in ties],
        "counts_by_channel": {c: dict(n) for c, n in sorted(counts.items(), key=lambda t: -sum(t[1].values()))},
        "counts": dict(Counter(side.values())),
        "checkpoints": {k: {kk: vv for kk, vv in v.items() if kk != "videos"} | {"n_videos": len(v["videos"])}
                        for k, v in ck.items()},
        "contamination": contamination,
        "notes": ["Splits apply to models trained from now on. Checkpoints listed under contamination saw those test/dev "
                  "videos during training; scores of those checkpoints on those videos are not clean.",
                  "EE and TK videos have no song ids; TK songs are grouped by the title rule, EE videos are all test anyway.",
                  "The manifest 'split' column (gold/ref/silver/fewshot) is for RQ1/RQ2 and is unchanged; this file is the "
                  "split for tab-transcription models (RQ3 and later)."],
    }
    out = Path(a.out)
    if a.check:
        old = json.loads(out.read_text())
        same = all(old[k] == split[k] for k in ("test", "dev", "train"))
        print("split unchanged" if same else "SPLIT DIFFERS from the frozen file")
        sys.exit(0 if same else 1)
    if out.exists():
        sys.exit(f"{out} exists and is frozen; use --check")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1, ensure_ascii=False))
    print(json.dumps({"counts": split["counts"], "counts_by_channel": split["counts_by_channel"],
                      "unseen_channels": split["unseen_channels"], "gz2h": split["gz2h_songs"],
                      "tk_test_groups": tk_test_groups, "ties": split["title_ties"],
                      "contamination_sizes": {k: {s: len(v[s]) for s in v} for k, v in contamination.items()}}, indent=1))


if __name__ == "__main__":
    main()
