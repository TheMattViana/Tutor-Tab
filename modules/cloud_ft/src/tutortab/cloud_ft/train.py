"""Fine-tune the Kong piano note model (or train it from scratch) on the TutorTab guitar pack; resumable.

    python -m tutortab.cloud_ft.train --pack PACK --work /content/work --out RUN_DIR --init kong --ckpt KONG.pth \
        --seed 0 [--max-hours 6] [--max-steps 60000] [--ckpt-minutes 10]

RUN_DIR (on Google Drive in Colab) receives:
  last.pt          model + optimizer + AMP scaler + state, written atomically every --ckpt-minutes and after every eval
  best.pt          weights at the best dev headline score
  log.jsonl        one line per eval
  results/         results.json, best_weights.pt, dev_notes/<op>/<id>.csv (written by --final, or automatically at
                   the end of training): small, meant to be copied back to the laptop
A rerun with the same RUN_DIR resumes from last.pt (same data stream: samples are a function of seed and index).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from . import kong as K
from . import score as S

ONSET_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
FRAME_GRID = (0.2,)        # the laptop frame threshold (FRAME_THR2); onset F1 does not depend on it
EVAL_ONSETS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)    # during training (frame 0.2): headline at the best of these
DEFAULTS = dict(batch=8, lr_backbone=1e-4, lr_head=5e-4, lr_scratch=5e-4, wd=1e-4, warmup=500, eval_every=1000,
                patience=8, plateau=3, w_onset=1.0, w_offset=0.5, w_frame=1.0, pos_weight_onset=1.0, clip=3.0,
                loss_clip=0.0, midi_lo=33, midi_hi=88, workers=4, infer_chunk_s=10.0, infer_overlap_s=1.0, infer_batch=8)


# recipe keys settable from the command line as floats (besides crop_s, p_bandmix, p_lesson, decay_mask_s)
RECIPE_FLOAT_KEYS = ("lesson_sustain_cap_s", "p_sep_bank", "sep_bank_shift_s", "sep_bank_p_shift", "sep_bank_p_eq",
                     # added 2026-12-09: MoisesDB real-band pack (--moises-pack)
                     "p_moises", "moises_lo_db", "moises_hi_db", "moises_p_solo", "moises_p_active")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pick_device(pref: str | None = None) -> str:
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# --------------------------------------------------------------------------- loss
def masked_bce(logit, target, mask, pos_weight=1.0, loss_clip=0.0):
    pw = None if pos_weight == 1.0 else torch.tensor(pos_weight, device=logit.device, dtype=torch.float32)
    l = F.binary_cross_entropy_with_logits(logit.float(), target, reduction="none", pos_weight=pw)
    if loss_clip and loss_clip > 0:
        l = l.clamp(max=float(loss_clip))
    return (l * mask).sum() / mask.sum().clamp(min=1.0)


def loss_fn(out, b, ks: slice, hp) -> dict:
    T = b["onset"].shape[1]
    o = {k: v[:, :T, ks] for k, v in out.items()}
    lc = float(hp.get("loss_clip", 0.0))
    lo = masked_bce(o["onset"], b["onset"], b["onset_m"], hp["pos_weight_onset"], lc)
    lf = masked_bce(o["frame"], b["frame"], b["frame_m"], 1.0, lc)
    loff = masked_bce(o["offset"], b["offset"], b["offset_m"], 1.0, lc)
    tot = hp["w_onset"] * lo + hp["w_frame"] * lf + hp["w_offset"] * loff
    return {"loss": tot, "onset": lo, "frame": lf, "offset": loff}


# --------------------------------------------------------------------------- inference + dev scoring
@torch.no_grad()
def infer(model, x: np.ndarray, dev: str, ks: slice, hp, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    """Onset / frame probabilities (T, P) for a waveform, in overlapping chunks (chunk centres kept)."""
    model.eval()
    T = len(x) // K.HOP + 1
    cf, of = int(hp["infer_chunk_s"] * K.FPS), int(hp["infer_overlap_s"] * K.FPS)
    step = cf - 2 * of
    P = ks.stop - ks.start
    P_on = np.zeros((T, P), np.float32)
    P_fr = np.zeros((T, P), np.float32)
    starts = list(range(0, max(1, T - 2 * of), step)) or [0]
    n = (cf - 1) * K.HOP
    clips = []
    for s in starts:
        a = (s - of) * K.HOP
        seg = np.zeros(n, np.float32)
        lo, hi = max(0, a), min(len(x), a + n)
        if hi > lo:
            seg[lo - a: hi - a] = x[lo:hi]
        clips.append((s, seg))
    for i in range(0, len(clips), hp["infer_batch"]):
        grp = clips[i: i + hp["infer_batch"]]
        wav = torch.from_numpy(np.stack([g[1] for g in grp])).to(dev)
        with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.float16, enabled=amp and dev == "cuda"):
            out = model(wav)
        on = torch.sigmoid(out["onset"][..., ks].float()).cpu().numpy()
        fr = torch.sigmoid(out["frame"][..., ks].float()).cpu().numpy()
        for (s, _), a_, b_ in zip(grp, on, fr):
            lo, hi = s, min(T, s + step)
            if hi > lo:
                P_on[lo:hi] = a_[of: of + hi - lo]
                P_fr[lo:hi] = b_[of: of + hi - lo]
    return P_on, P_fr


def dev_windows(it) -> list[list[float]]:
    if it["kind"] == "guitarset":
        return [[0.0, it["duration_s"]]]
    return S.merged_windows(it["spans"], 3.0, it["duration_s"])


def dev_probs(model, pack: D.Pack, items, dev, ks, hp, amp) -> dict:
    """id -> list of (window start s, P_on, P_fr)."""
    out = {}
    for it in items:
        ws = []
        for w0, w1 in dev_windows(it):
            x = pack.read(it, w0, int(round((w1 - w0) * D.SR)))
            on, fr = infer(model, x, dev, ks, hp, amp)
            ws.append((w0, on, fr))
        out[it["id"]] = ws
    return out


def notes_of(probs_ws, onset_thr, frame_thr, midi_lo, windows) -> list[dict]:
    notes = []
    for w0, on, fr in probs_ws:
        for n in S.decode(on, fr, onset_thr, frame_thr, K.FPS, midi_lo):
            notes.append(dict(n, t=round(n["t"] + w0, 4)))
    notes = [n for n in notes if S.in_spans(n["t"], windows)]
    notes.sort(key=lambda n: (n["t"], n["pitch"]))
    return notes


def score_items(items, probs, onset_thr, frame_thr, midi_lo) -> tuple[dict, list[dict]]:
    rows = []
    for it in items:
        notes = notes_of(probs[it["id"]], onset_thr, frame_thr, midi_lo, dev_windows(it))
        ref = [{"t": n["t_ref"], "pitch": n["pitch"]} for n in it["notes"]]
        c = S.file_counts(ref, it["spans"], notes)
        rows.append({"file": it["id"], "channel": "guitarset" if it["kind"] == "guitarset" else it["channel"],
                     "grade": it.get("grade"), **c})
    return S.groups(rows), rows


def sweep(items, probs, midi_lo, onsets, frames) -> dict:
    res = {}
    for f in frames:
        for o in onsets:
            gr, _ = score_items(items, probs, o, f, midi_lo)
            res[f"{o}/{f}"] = {"headline": S.headline(gr), "f1_rule": round(S.f1_rule(gr), 4), "groups": gr}
    return res


# --------------------------------------------------------------------------- main loop
def build_model(init: str, ckpt: str | None, dev: str) -> tuple[torch.nn.Module, dict]:
    model = K.KongNoteModel()
    info = {"init": init}
    if init == "kong":
        if not ckpt:
            raise SystemExit("--init kong needs --ckpt (download it with kong.download_checkpoint)")
        info.update(K.load_pretrained(model, ckpt))
        info["unexpected"] = info["unexpected"][:10]
    return model.to(dev), info


def make_loader(sampler, start_sample: int, batch: int, workers: int):
    from torch.utils.data import DataLoader

    class Range(torch.utils.data.Sampler):
        def __init__(self, a):
            self.a = a

        def __iter__(self):
            return iter(range(self.a, self.a + (1 << 40)))

        def __len__(self):
            return 1 << 40

    return DataLoader(D.TorchDataset(sampler), batch_size=batch, sampler=Range(start_sample), num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
                      prefetch_factor=4 if workers > 0 else None, worker_init_fn=_worker_init)


def _worker_init(_):
    torch.set_num_threads(1)


def run(a) -> dict:
    hp = dict(DEFAULTS)
    for k in DEFAULTS:
        v = getattr(a, k, None)
        if v is not None:
            hp[k] = v
    recipe = dict(D.DEFAULT_RECIPE)
    for k in ("crop_s", "p_bandmix", "p_lesson", "decay_mask_s"):
        if getattr(a, k, None) is not None:
            recipe[k] = getattr(a, k)
    if getattr(a, "lesson_neg_frame", False):
        recipe["lesson_neg_frame"] = True
    for k in RECIPE_FLOAT_KEYS:                    # added 2026-12-08 (defaults keep the earlier recipe)
        if getattr(a, k, None) is not None:
            recipe[k] = getattr(a, k)
    if getattr(a, "lesson_frame_mode", None) is not None:
        recipe["lesson_frame_mode"] = a.lesson_frame_mode
    if getattr(a, "sep_bank_aug", False):
        recipe["sep_bank_aug"] = True
    if getattr(a, "moises_frame_mode", None) is not None:
        recipe["moises_frame_mode"] = a.moises_frame_mode
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = pick_device(a.device)
    amp = dev == "cuda" and not a.no_amp
    pack = D.Pack(a.pack, a.work)
    moises = (D.MoisesPack(a.moises_pack, a.work, skip_short=bool(getattr(a, "moises_skip_short", False)))
              if getattr(a, "moises_pack", None) else None)
    if moises is not None and float(recipe.get("p_moises", 0.0)) <= 0:
        raise SystemExit("--moises-pack given but --p-moises is 0: set --p-moises (e.g. 0.2)")
    if moises is None and float(recipe.get("p_moises", 0.0)) > 0:
        raise SystemExit("--p-moises > 0 needs --moises-pack")
    ks = K.key_range(hp["midi_lo"], hp["midi_hi"])
    dev_items = pack.split("dev")
    model, init_info = build_model(a.init, a.ckpt, dev)
    if a.init == "scratch":
        hp["lr_backbone"] = hp["lr_head"] = hp["lr_scratch"]
    opt = torch.optim.AdamW(model.param_groups(hp["lr_backbone"], hp["lr_head"]), weight_decay=hp["wd"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    state = {"step": 0, "train_s": 0.0, "best": -1.0, "best_step": -1, "lr_scale": 1.0, "last_cut": 0, "evals": [],
             "done": False}
    cfg = {"init": a.init, "seed": a.seed, "hp": hp, "recipe": recipe, "pack": pack.meta.get("name"),
           "pack_version": pack.meta.get("version"),
           "moises_pack": ({"name": moises.meta.get("name"), "version": moises.meta.get("version"),
                            "train_tracks": len(moises.items),
                            "skip_short": bool(getattr(a, "moises_skip_short", False))} if moises is not None else None), "device": dev, "amp": amp, "init_info": init_info,
           "torch": torch.__version__, "python": platform.python_version(),
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None}
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if ck["cfg"]["init"] != a.init or ck["cfg"]["seed"] != a.seed:
            raise SystemExit(f"{out} holds a run with init={ck['cfg']['init']} seed={ck['cfg']['seed']}; "
                             "use another --out")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        log(f"resumed at step {state['step']} ({state['train_s'] / 3600:.2f} h trained, best {state['best']} "
            f"@ {state['best_step']})")
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log(f"device {dev} amp {amp} params {K.n_params(model) / 1e6:.1f} M; train lessons "
        f"{len(pack.split('train', 'lesson'))}, GuitarSet {len(pack.split('train', 'guitarset'))}; dev {len(dev_items)}")

    def save_last():
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                     "state": state, "cfg": cfg}, out / "last.pt")

    if state["step"] == 0 and not state["evals"] and not a.final_only and not a.no_step0_eval:
        # step-0 dev score: for --init kong this is the zero-shot piano model (a fidelity check of the
        # reimplementation: published zero-shot GuitarSet note F1 is about .55); for scratch it is chance level
        ev = evaluate(model, pack, dev_items, dev, ks, hp, amp)
        state["evals"].append({"step": 0, "headline": ev["headline"], "onset_thr": ev["onset_thr"], "loss": None})
        with open(out / "log.jsonl", "a") as fh:
            fh.write(json.dumps({"step": 0, "train_h": 0.0, **ev}) + "\n")
        log(f"step 0 ({a.init}) dev headline {ev['headline']:.4f} @on {ev['onset_thr']} GS {ev['guitarset_f1']}")
        save_last()
    if not state["done"] and not a.final_only:
        sampler = D.CropSampler(pack, recipe, hp["midi_lo"], hp["midi_hi"], a.seed, moises=moises)
        loader = make_loader(sampler, state["step"] * hp["batch"], hp["batch"], hp["workers"])
        it_b = iter(loader)
        last_ck = time.time()
        t_seg, n_seg, agg = time.time(), 0, {"loss": 0.0, "onset": 0.0, "frame": 0.0, "offset": 0.0}
        budget_s = a.max_hours * 3600 if a.max_hours else float("inf")
        stop = None
        model.train()
        while True:
            if state["step"] >= a.max_steps:
                stop = "max_steps"
            elif state["train_s"] >= budget_s:
                stop = "max_hours"
            if stop:
                break
            t_step = time.time()
            b = {k: v.to(dev, non_blocking=True) for k, v in next(it_b).items()}
            step = state["step"]
            warm = min(1.0, (step + 1) / max(1, hp["warmup"]))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * state["lr_scale"] * warm
            with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.float16, enabled=amp):
                o = model(b["wav"])
            L = loss_fn(o, b, ks, hp)
            opt.zero_grad(set_to_none=True)
            scaler.scale(L["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], hp["clip"])
            scaler.step(opt)
            scaler.update()
            state["step"] += 1
            state["train_s"] += time.time() - t_step
            n_seg += 1
            for k in agg:
                agg[k] += float(L[k].detach())
            if state["step"] in (10, 50) or (state["step"] == 20 and a.max_steps < 50):
                sps = (time.time() - t_seg) / n_seg
                log(f"timing: {sps:.2f} s/step at batch {hp['batch']} x {recipe['crop_s']} s -> "
                    f"{sps * hp['eval_every'] / 60:.1f} min per {hp['eval_every']}-step block, "
                    f"{3600 / sps:.0f} steps/h (first steps include worker start-up)")
            if state["step"] % hp["eval_every"] == 0 or state["step"] >= a.max_steps:
                ev = evaluate(model, pack, dev_items, dev, ks, hp, amp)
                rec = {"step": state["step"], "train_h": round(state["train_s"] / 3600, 3),
                       **{k: round(v / max(1, n_seg), 5) for k, v in agg.items()},
                       "s_per_step": round((time.time() - t_seg) / max(1, n_seg), 3), **ev,
                       "lr": [g["lr"] for g in opt.param_groups]}
                state["evals"].append({k: rec[k] for k in ("step", "headline", "onset_thr", "loss")})
                with open(out / "log.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if ev["headline"] > state["best"]:
                    state["best"], state["best_step"] = ev["headline"], state["step"]
                    atomic_save({"model": model.state_dict(), "cfg": cfg, "step": state["step"], "dev": ev},
                                out / "best.pt")
                elif (state["step"] - state["best_step"] >= hp["plateau"] * hp["eval_every"]
                      and state["step"] - state["last_cut"] >= hp["plateau"] * hp["eval_every"]):
                    state["lr_scale"] *= 0.5
                    state["last_cut"] = state["step"]
                    log(f"no dev gain for {hp['plateau']} evals: lr x{state['lr_scale']}")
                log(f"step {state['step']} loss {rec['loss']:.4f} (on {rec['onset']:.4f} fr {rec['frame']:.4f} off "
                    f"{rec['offset']:.4f}) dev headline {ev['headline']:.4f} @on {ev['onset_thr']} GS "
                    f"{ev['guitarset_f1']} best {state['best']:.4f}@{state['best_step']} "
                    f"[{state['train_s'] / 3600:.2f} h]")
                model.train()
                t_seg, n_seg, agg = time.time(), 0, {k: 0.0 for k in agg}
                if state["step"] - state["best_step"] >= hp["patience"] * hp["eval_every"]:
                    stop = "early_stop"
                save_last()
                last_ck = time.time()
                if stop:
                    break
            elif time.time() - last_ck >= a.ckpt_minutes * 60:
                save_last()
                last_ck = time.time()
                log(f"checkpoint at step {state['step']}")
        state["done"] = True
        state["stopped"] = stop
        save_last()
        del loader, it_b
    return final(model, pack, dev_items, dev, ks, hp, amp, out, cfg, state)


def evaluate(model, pack, dev_items, dev, ks, hp, amp) -> dict:
    probs = dev_probs(model, pack, dev_items, dev, ks, hp, amp)
    best = None
    for o in EVAL_ONSETS:
        gr, _ = score_items(dev_items, probs, o, FRAME_GRID[0], hp["midi_lo"])
        h = S.headline(gr)
        if best is None or h > best[0]:
            best = (h, o, gr)
    h, o, gr = best
    return {"headline": round(h, 4), "onset_thr": o, "guitarset_f1": gr.get("guitarset", {}).get("f1"),
            "groups": {k: v.get("f1") for k, v in gr.items()}}


def final(model, pack, dev_items, dev, ks, hp, amp, out: Path, cfg, state) -> dict:
    """Best checkpoint -> full threshold sweep on dev -> results/ (json, weights, dev notes at the chosen points)."""
    res_dir = out / "results"
    res_dir.mkdir(exist_ok=True)
    src = out / "best.pt" if (out / "best.pt").exists() else None
    if src:
        model.load_state_dict(torch.load(src, map_location="cpu", weights_only=False)["model"])
    log(f"final: sweeping thresholds with {'best.pt' if src else 'current weights'}")
    probs = dev_probs(model, pack, dev_items, dev, ks, hp, amp)
    sw = sweep(dev_items, probs, hp["midi_lo"], ONSET_GRID, FRAME_GRID)
    op = max(sw, key=lambda k: (sw[k]["headline"], float(k.split("/")[0])))
    op_rule = max(sw, key=lambda k: (sw[k]["f1_rule"], float(k.split("/")[0])))
    ops = {"headline": op, "f1_rule": op_rule}
    per_file = {}
    for name, key in ops.items():
        o, f = map(float, key.split("/"))
        _, rows = score_items(dev_items, probs, o, f, hp["midi_lo"])
        per_file[name] = {r["file"]: {"recall": list(r["recall"]), "precision": list(r["precision"])} for r in rows}
        for it in dev_items:
            S.write_notes_csv(notes_of(probs[it["id"]], o, f, hp["midi_lo"], dev_windows(it)),
                              res_dir / "dev_notes" / name / f"{it['id']}.csv")
    weights = res_dir / "best_weights.pt"
    atomic_save({"model": {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                 "cfg": cfg, "step": state.get("best_step")}, weights)
    result = {
        "what": "Kong piano CRNN fine-tuned on TutorTab guitar (Colab); dev scores are DETECTION F1 +-50 ms at offset 0 "
                "(the laptop standing score is end to end: run scripts/cloud_import.py on this folder)",
        "init": cfg["init"], "seed": cfg["seed"], "pack": cfg.get("pack"), "gpu": cfg.get("gpu"),
        "torch": cfg.get("torch"), "steps": state["step"], "train_hours": round(state["train_s"] / 3600, 3),
        "best_step": state.get("best_step"), "stopped": state.get("stopped"),
        "operating_points": {k: {"onset_thr": float(v.split("/")[0]), "frame_thr": float(v.split("/")[1]),
                                 "headline_det_mean_A": sw[v]["headline"], "f1_rule": sw[v]["f1_rule"],
                                 "groups": sw[v]["groups"], "files": per_file[k]} for k, v in ops.items()},
        "dev_ids": [it["id"] for it in dev_items],
        "sweep": {k: {"headline": v["headline"], "f1_rule": v["f1_rule"]} for k, v in sw.items()},
        "evals": state.get("evals", []), "hp": hp, "recipe": cfg.get("recipe"), "midi_range": [hp["midi_lo"], hp["midi_hi"]],
        "fps": K.FPS,
    }
    atomic_json(result, res_dir / "results.json")
    for f in ("log.jsonl", "config.json"):
        if (out / f).exists():
            (res_dir / f).write_text((out / f).read_text())
    log(f"results -> {res_dir}: headline (det mean_A) {sw[op]['headline']} at {op}; f1-rule point {op_rule}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--work", required=True, help="local scratch dir for decoded audio")
    ap.add_argument("--out", required=True, help="run dir (Google Drive in Colab): checkpoints + results")
    ap.add_argument("--init", choices=("kong", "scratch"), default="kong")
    ap.add_argument("--ckpt", help="Kong checkpoint .pth (for --init kong)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--max-hours", type=float, default=None, help="training-time budget (summed over sessions)")
    ap.add_argument("--ckpt-minutes", type=float, default=10.0)
    ap.add_argument("--final-only", action="store_true", help="skip training; sweep + export from best.pt")
    ap.add_argument("--skip-prepare", action="store_true")
    ap.add_argument("--no-step0-eval", action="store_true", help="skip the dev score before training")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=None)
    for k in ("crop_s", "p_bandmix", "p_lesson", "decay_mask_s"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    ap.add_argument("--lesson-neg-frame", action="store_true",
                    help="supervise non-sounding lesson frames as negative outside the [sustain_s, decay_mask_s] tail")
    ap.add_argument("--lesson-frame-mode", choices=D.LESSON_FRAME_MODES, default=None,
                    help="lesson frame supervision (overrides --lesson-neg-frame): onset_only | neg_after_decay | "
                         "mask_until_next (mask the ring after each labelled onset until the next onset of that pitch, "
                         "--lesson-sustain-cap-s or the span end; negatives elsewhere inside spans)")
    for k in RECIPE_FLOAT_KEYS:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    ap.add_argument("--sep-bank-aug", action="store_true",
                    help="augment sep_bank clips: offset, pitch shift (labels moved), EQ, peak norm + random gain")
    ap.add_argument("--moises-pack", default=None,
                    help="MoisesDB real-band pack dir (scripts/moises_pack.py); sampled w.p. --p-moises. Its audio is "
                         "decoded to --work on first use (also with --skip-prepare)")
    ap.add_argument("--moises-frame-mode", choices=("auto", "full", "onset"), default=None,
                    help="MoisesDB targets: full = GuitarSet rule with the pseudo-label durations; onset = lesson "
                         "mask_until_next without durations (frame positives 50 ms, ring masked, no offsets); auto "
                         "(default) = full for tracks whose teacher durations look sane (dur_ok), onset otherwise")
    ap.add_argument("--moises-skip-short", action="store_true",
                    help="drop MoisesDB tracks flagged teacher_short_notes (dur_ok=false) instead of onset-only training")
    a = ap.parse_args(argv)
    if not a.skip_prepare:
        D.prepare(Path(a.pack), Path(a.work), log)
    if a.moises_pack:
        D.prepare_moises(Path(a.moises_pack), Path(a.work), log)
    return run(a)


if __name__ == "__main__":
    main()
