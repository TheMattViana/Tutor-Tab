"""Prepare GuitarSet material for the fingerpick-vs-strum gate and the band-path role model (resumable).

    PYTHONPATH=src python scripts/gate_data.py [--players 00 01 02 03 04] [--device mps] [--batch 12]

GuitarSet players 00-04 only (00-03 train, 04 dev in tutortab.chord_data.gs_split; player 05 is test and is refused).
For every take two versions are prepared, each exactly as the pipeline would see it:
  solo  the clean mic recording -> Kong `kong_run` preset (sep_v2_s0, the solo-path detector) probabilities
  band  the take mixed over a TRAIN-side backing excerpt (Demucs drums/bass/piano/vocals stems of train-side songs, the
        band-mix backing of the gta-cloud mix_v1 pack; backing.json sides are all "train"), guitar-to-backing level
        uniform in [-6, +6] dB (active RMS), seeded by the take name -> htdemucs_6s guitar+other stem (as
        detector_input auto does for band recordings) -> Kong `kong_run_band` preset (mix_s1) probabilities
For both: tutortab.arrange.onset_features of the detector input (what transcribe passes to arrange.build).
Everything lands in outputs/cache/gate_data/ (gitignored): <take>.<solo|band>.npz with on/fr probabilities (float16) and
onset env/breadth; band audio (16 kHz mono guitar+other and the mix) as wav. A take whose npz exists is skipped.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tutortab import arrange as ar  # noqa: E402
from tutortab import chord_data as cd  # noqa: E402
from tutortab import transcribe as tx  # noqa: E402

OUT = ROOT / "outputs/cache/gate_data"
BACKING = ROOT.parent / "gta-cloud/outputs/cloud_pack/mix_v1/backing"
LEVEL_DB = (-6.0, 6.0)


def load(p, sr):
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def active_rms(x, sr, floor_db=35.0):
    n = int(0.05 * sr)
    m = len(x) // n
    if m == 0:
        return 0.0
    e = (x[: m * n].reshape(m, n) ** 2).mean(1)
    keep = e >= e.max() * 10 ** (-floor_db / 10)
    return float(np.sqrt(e[keep].mean())) if keep.any() else 0.0


def rng_for(name):
    return np.random.default_rng(int(hashlib.sha256(("gate:" + name).encode()).hexdigest()[:12], 16))


def backing_excerpt(n16, rng, sources):
    src = sources[int(rng.integers(len(sources)))]
    stems = [load(BACKING / src["id"] / f"{s}.flac", 16000) for s in src["stems"]]
    L = min(len(s) for s in stems)
    best, start = -1.0, 0
    for _ in range(20):                       # a loud part (active RMS >= half the song's), as cloud_ft band_mix
        a = int(rng.uniform(0, max(1, L - n16)))
        r = active_rms(sum(s[a: a + n16] for s in stems), 16000)
        if r >= 0.5 * src["rms"]:
            start = a
            break
        if r > best:
            best, start = r, a
    seg = sum(s[start: start + n16] * float(10 ** (rng.uniform(-6, 6) / 20)) for s in stems)
    if len(seg) < n16:
        seg = np.tile(seg, int(np.ceil(n16 / max(1, len(seg)))))[:n16]
    return seg.astype(np.float32), src["id"]


def make_mix(stem, sources):
    """44.1 kHz mono mix of the take over a backing excerpt (backing upsampled from its 16 kHz stems)."""
    import librosa
    g = load(cd.gs_audio(stem), 44100)
    rng = rng_for(stem)
    b16, bid = backing_excerpt(int(np.ceil(len(g) / 44100 * 16000)) + 16, rng, sources)
    b = librosa.resample(b16, orig_sr=16000, target_sr=44100)[: len(g)]
    if len(b) < len(g):
        b = np.pad(b, (0, len(g) - len(b)))
    lvl = float(rng.uniform(*LEVEL_DB))
    gr, br = active_rms(g, 44100), active_rms(b, 44100)
    y = g + b * (gr / max(br, 1e-9) * 10 ** (-lvl / 20))
    y = (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32)
    return y, {"backing": bid, "level_db": round(lvl, 2)}


def demucs_batch(items, device):
    """items: [(stem, mix44)]. Writes OUT/<stem>.band_go.wav (16 kHz mono guitar+other) for each."""
    import soundfile as sf
    sep = {**tx.SEP_DEFAULT, **(tx.load_config().get("separator") or {}), "device": device}
    py = tx.rpath(sep["python"])
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        files = []
        for stem, y in items:
            f = td / f"{stem}.wav"
            sf.write(f, y, 44100, subtype="FLOAT")
            files.append(f)
        r = subprocess.run([str(py), "-m", "demucs.separate", "-n", sep["model"], "-d", device, "--float32", "-o",
                            str(td / "sep"), *map(str, files)], capture_output=True, text=True, env=tx.offline_env())
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-1500:])
        for stem, _ in items:
            d = td / "sep" / sep["model"] / stem
            go = sum(sf.read(d / f"{s}.wav", dtype="float32")[0].mean(1) for s in ("guitar", "other"))
            import librosa
            go16 = librosa.resample(go.astype(np.float32), orig_sr=44100, target_sr=16000)
            tmp = OUT / f"{stem}.band_go.tmp.wav"
            sf.write(tmp, go16, 16000, subtype="FLOAT")
            tmp.rename(OUT / f"{stem}.band_go.wav")


def kong(cfg, preset, device):
    return tx.KongDetector({**cfg, "kong_run": preset, "kong_device": device, "tuning_normalize": False})


def save_npz(path, on, fr, of, meta):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, on=on.astype(np.float16), fr=fr.astype(np.float16), env=of["env"].astype(np.float32),
                        breadth=of["breadth"].astype(np.float32), meta=json.dumps(meta))
    tmp.rename(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", nargs="*", default=["00", "01", "02", "03", "04"])
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--limit", type=int, help="first N takes only (smoke test)")
    a = ap.parse_args(argv)
    if any(cd.gs_split(p + "_") == "test" for p in a.players):
        raise SystemExit("GuitarSet player 05 is test-side; refused")
    OUT.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    cfg = tx.load_config()
    sources = [s for s in json.loads((BACKING / "backing.json").read_text())["sources"] if s.get("side") == "train"]
    takes = sorted(p.stem for p in cd.gs_files() if p.stem[:2] in a.players)
    takes = takes[: a.limit] if a.limit else takes
    print(f"{len(takes)} takes, {len(sources)} train-side backing songs", flush=True)
    # solo path
    ks = kong(cfg, cfg["kong_run"], a.device)
    for i, st in enumerate(takes):
        f = OUT / f"{st}.solo.npz"
        if f.exists():
            continue
        on, fr = ks.probabilities(cd.gs_audio(st), f"gate-gs-{st}")
        of = ar.onset_features(load(cd.gs_audio(st), 16000), 16000)
        save_npz(f, on, fr, of, {"take": st, "path": "solo", "preset": cfg["kong_run"]})
        if i % 20 == 0:
            print(f"solo {i}/{len(takes)}", flush=True)
    # band path: mixes -> demucs (batched) -> kong
    todo = [st for st in takes if not (OUT / f"{st}.band_go.wav").exists()]
    for i in range(0, len(todo), a.batch):
        items, metas = [], {}
        for st in todo[i: i + a.batch]:
            y, m = make_mix(st, sources)
            items.append((st, y))
            metas[st] = m
            import librosa
            sf.write(OUT / f"{st}.band_mix.wav", librosa.resample(y, orig_sr=44100, target_sr=16000), 16000, subtype="PCM_16")
            (OUT / f"{st}.band.json").write_text(json.dumps(m))
        demucs_batch(items, a.device)
        print(f"demucs {min(i + a.batch, len(todo))}/{len(todo)}", flush=True)
    kb = kong(cfg, cfg["kong_run_band"], a.device)
    for i, st in enumerate(takes):
        f = OUT / f"{st}.band.npz"
        if f.exists():
            continue
        go = OUT / f"{st}.band_go.wav"
        on, fr = kb.probabilities(go, f"gate-gsband-{st}")
        of = ar.onset_features(load(go, 16000), 16000)
        save_npz(f, on, fr, of, {"take": st, "path": "band", "preset": cfg["kong_run_band"],
                                 **json.loads((OUT / f"{st}.band.json").read_text())})
        if i % 20 == 0:
            print(f"band kong {i}/{len(takes)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
