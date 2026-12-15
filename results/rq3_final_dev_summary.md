# TutorTab — Consolidated Dev Results & Ablations Summary (2026-12-06)

> **Scope:** All selection, sweeps, ablations, and diagnostics below are **dev-only** (12 Grade-A dev lessons + GuitarSet player `04`, plus *Layla* report-only). The final held-out end-to-end test split remains locked for one final run via `scripts/run_final_test.py --confirm-final-test`.

---

## 1. Main End-to-End Progression (Dev Standing Score)

**Standing score:** mean exact `(onset ±50 ms, pitch, string, fret)` F1 across the 12 Grade-A dev lessons (`printed_A`: 8, `gz2h_A`: 4), offset fixed at 0, precision inside labelled spans.

| System (Detector + Playing Model) | Operating Point (`onset / frame`) | Standing E2E F1 | Det F1 (A) | GuitarSet-04 Det / E2E | Paired Bootstrap vs. `r7 + r3` (10k) |
|---|---|---:|---:|---:|---|
| Basic Pitch + `r3` | default | `.348` | `.435` | `.703` / — | — |
| Custom CRNN `r7` + `r3` | `0.93 / 0.2` *(frame sweep unchanged)* | `.5063` | `.6087` | `.8279` / `.6475` | baseline |
| Custom CRNN `r7` + **`r4`** | `0.93 / 0.2` | `.5140` | `.6087` | `.8279` / `.6629` | `+.0077` |
| Kong `mix_v1_s0` + `r3` *(Colab default)* | `0.2 / 0.2` | `.4924` | `.6463` | `.8474` / — | `-.0139` *(note-ringing bug)* |
| Kong `mix_v1_s0` + `r3` *(frame-tuned)* | `0.2 / 0.97` | `.5407` | `.6463` | `.8474` / `.6970` | `[+.013, +.058]`, `p = .001` |
| Kong `mix_v2_v4_s0` + **`r4`** *(+109 v4-rescued)* | `0.15 / 0.5 + cap 0.3s` | `.5429` | `.6477` | `.8390` / `.6869` | `+.0366` |
| Kong `mix_v1_s1` + **`r4`** | `0.15 / 0.9999` | `.5638` | `.6671` | `.8393` / `.6738` | `[+.0197, +.1105]`, `p = .0002` |
| Kong `sep_v1_s0` + **`r4`** | `0.15 / 0.999` | **`.5803`** | `.6667` | `.8404` / `.6840` | `[+.0433, +.1120]`, `p = .0000` |
| Kong `ens_s1_sep` + `r3` | `0.15 / 0.999` (`0.2/0.97` GS) | `.5788` | `.6715` | `.8500` / **`.7081`** | — |
| **Kong `ens_all3` + `r4`** | `0.175 / 0.99` | `.5851` | `.6714` | `.8466` / `.6816` | `[+.0507, +.1076]`, `p = .0000` |
| **Kong `ens_all3` + `r4` + `kong_string_probe` (`w=1.0`) *(new best)*** | **`0.175 / 0.99`** | **`.5997`** | **`.6714`** | `.8466` / **`.7280`** | **`[+.0623, +.1245]`, `p = .0000`** *(vs `ens_all3+r4`: `[+.0055, +.0220]`, `p = .0001`)* |

Sources: `results/kong-e2e-sweep.json`, `results/kong-seeds-e2e.json`, `results/kong-ensemble-eval.json`, `results/kong-r4-e2e.json`, `results/kong-embed-fusion-e2e.json`.

---

## 1b. Breakthrough: Frozen Kong Acoustic Embeddings for String Assignment (`kong_string_probe`)

- **Insight:** Kong's `frame_model` and `reg_onset_model` already produce 1,024-d contextual acoustic embeddings right before their `fc` heads (zero extra forward pass at inference).
- **Standalone per-note string accuracy (zero BiGRU, zero HMM):**
  - `cnn3` (`r3`): `.8377` dev lessons macro / `.5816` GuitarSet-04
  - `cnn4b` (`r4`, AB + electric): `.8746` dev lessons macro / `.5517` GuitarSet-04
  - **`kong_string_probe` (2-layer MLP on 735 train lessons + GS 00–03, 297k notes):** **`.9237`** dev lessons macro (`+.049` over `cnn4b`), **`.8627`** GuitarSet-04 (**`+.311` over `cnn4b`**).
- **End-to-end fusion (`r4 BiGRU(cnn4b) + w * kong_string_probe + HMM` on `Kong ens_all3`):**
  - `w = 0.0` (`r4` alone): `.5851` standing / `.6816` GuitarSet-04 e2e
  - **`w = 1.0`:** **`.5997`** standing (`e2e_mean_AB = .6143`, conditional accuracy **`89.3%`**) / **`.7280`** GuitarSet-04 e2e (`p = .0001` vs. `r4` alone)
  - `probe_hmm_only` (zero BiGRU): `.5786` standing / **`.7596`** GuitarSet-04 e2e.

---

## 1c. Non-Model *Layla* Upgrades & Next Colab Pack (`sep_v2_bandmix`)

- **Stem-routed beats (`drums + bass` → `beat_this`):** Cut *Layla*'s over-counted bars from **`128 → 114`** (halfway to true `100`, zero retraining).
- **Repeat-section onset-probability pooling (`alpha = 0.2`):** Raised *Layla* lick-phrase precision `.6842 → .7011`, phrase F1 `.5714 → .5746`, and exact e2e recall `.2830 → .2981` (`722 → 691` notes).
- **Root-cause fix for Kong's `frame=0.999` drift (`cloud_ft/data.py` & `train.py`):** Found that lessons previously had `frame_m = 0` everywhere except positive 50 ms onset windows (zero negative frame supervision), pushing frame logits to `+∞`. Added `--lesson-neg-frame` (supervises non-sounding pitches/frames as negative outside a `[50 ms, 600 ms]` decay tail) + `--loss-clip` + `sep_bank` support (`11/11` tests pass).
- **Ready-to-upload Colab pack staged in `~/Downloads/TutorTab_Colab_Upload/tutortab_pack_sep_v2_bandmix.tar` (5.07 GB):** 685 Grade A+B lessons + 240 GuitarSet (all Demucs `guitar_plus_other`) + **8,000 true post-Demucs separated band-mix clips (`bank_v1`)** + upgraded `cloud_ft` loss code. Run on Colab L4 with `PACK_NAME = "sep_v2_bandmix"` and `EXTRA_ARGS = "--lesson-neg-frame --loss-clip 2.0"`.

---

## 2. Key Diagnostic Finding: Why Better Detection Initially Hurt End-to-End F1

- **Symptom:** Fine-tuned Kong (`mix_v1_s0` at `0.2 / 0.2`) beat `r7` on note detection (`.646` vs. `.609`) yet *lost* on end-to-end string+fret F1 (`.492` vs. `.506`).
- **Root cause:** Piano-pretrained Kong predicts much longer note decays (`p90` duration `3.75 s` vs. `1.39 s` for `r7`), doubling polyphony (`4.75` vs. `2.29`) and same-string overlaps (`10.8/s` vs. `5.8/s`). Those fake overlaps forced the BiGRU + HMM playing model to push true notes onto wrong strings (conditional string+fret accuracy dropped from `81.6%` to `71.0%`).
- **Fix & calibration insight:**
  - Raising `frame_thr` closes **98%** of the conditional-accuracy gap, but the optimal `frame_thr` shifts sharply with training step (`0.97` at 7k steps → `0.999` at 10k → `0.9999` at 19k) as frame logits sharpen.
  - **Calibration-free duration clamping (`max_dur_s = 0.3 s` at fixed `frame_thr = 0.5`)** recovers nearly the full gain across every seed without per-checkpoint frame tuning (`mix_s0 .5382`, `mix_s1 .5523`, `sep_s0 .5611`, `mix_v2_v4_s0+r4 .5429`).

---

## 3. Full-Band Robustness (`bandmix`, GuitarSet-04 Detection F1)

| Model | Inference Input | Unmixed | `+6 dB` | `0 dB` | `-6 dB` | `-12 dB` | Hard-Mix Summary (`0/-6/-12`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Kong mix_v1_s0` (`--p-bandmix 0.25`) | raw mix | `.8472` | `.8106` | `.7762` | `.7158` | `.6147` | `.7022` |
| **`Kong mix_v1_s0` (`--p-bandmix 0.25`)** | **Demucs `guitar+other`** | `.8464` | **`.8299`** | **`.8048`** | **`.7681`** | **`.6990`** | **`.7581`** |
| `Kong sep_v1_s0` (`--p-bandmix 0`) | Demucs `guitar+other` | `.8472` | `.8255` | `.8016` | `.7505` | `.6530` | `.7401` |

- **Takeaways:** (1) Demucs `guitar+other` at inference adds `+8.4` pts at `-12 dB` (`.615 → .699`, **+23 pts** over the earlier CRNN's `.47`). (2) Training-time band-mix augmentation (`--p-bandmix 0.25`) is essential even when inference uses Demucs (`sep_v1` without band-mix loses `4.6` pts at `-12 dB`). (3) Keep **raw mix** for the per-string CNN (`cnnsep` slightly dropped `mix_s0` from `.5407 → .5387`).

---

## 4. Playing Model Progression (`gta-model`, Ground-Truth Notes on Dev)

| Playing Model | Dev Lessons Macro | Dev Lessons Pooled | GuitarSet-04 | Electric Dev | Feasible |
|---|---:|---:|---:|---:|---|
| Baseline: lowest-fret | `.8606` | `.8739` | `.4554` | `.4565` | Yes |
| Baseline: HMM + `cnn3` | `.9005` | `.8936` | `.7348` | `.5985` | Yes |
| `r3` (`r3_p100/d3` + `cnn3`) | `.9280` | `.9233` | `.8188` | `.6550` | Yes |
| **`r4_ab/d4` + `cnn4b` *(exported)*** | **`.9417`** | **`.9329`** | **`.8207`** | `.6440` | **Yes** |
| `r4_abe/d4` + `cnn4b` | `.9395` | `.9334` | `.8120` | `.6670` | Yes |
| `r4_ab/d4_noise` + `cnn4b` *(synthetic detector noise)* | `.9288` | `.9231` | `.7810` | `.6300` | No |

Source: `gta-model/results/playing-model-r4.json`, `results/kong-r4-noise-e2e.json`. Adding open electric guitar notes (`Guitar-TECHS` + `EGSet12`) lifted the per-string CNN (`cnn4b` vs. `cnn3`: `.8746` vs. `.8377` lessons, `.6072` vs. `.5414` electric), while hurting the note detector (`gta-electric` negative result). Synthetic detector-noise augmentation (`d4_noise`) helped the noisier `r7` detector (`r7` e2e `.5140 → .5278`), but hurt clean frame-fixed Kong (`ens_all3` `.5851 → .5796`, GuitarSet e2e `.6816 → .6251`), confirming clean `r4_ab/d4` as the winner.

---

## 5. "Transcribe-by-Ear" Playability & *Layla* Full-Band Check

### Dev Ergonomic Playability (12 Grade-A Lessons, `results/kong-playability-dev.json`)
| System | Pitch+Time F1 (`±50 ms`) | Exact String+Fret F1 | Ergonomic % of Alt Fingerings | Mean Fret Jump | Same-String Overlap % |
|---|---:|---:|---:|---:|---:|
| Human reference tab | `1.000` | `1.000` | — | `3.83` | `6.95%` |
| `r7 + r3` | `.5872` | `.5017` | `96.4%` | `3.70` | `61.99%` |
| `Kong mix_s0 (0.2/0.2) + r3` | `.6178` | `.4518` | `96.5%` | `3.25` | `59.35%` |
| **`Kong ens_all3 (0.175/0.99) + r4`** | **`.6416`** | **`.5736`** | **`97.4%`** | **`3.45`** | **`28.40%`** |

### *Layla* Full-Band Studio Recording (`Q_L-0Ryhmic`, Report-Only, Demucs `guitar+other`)
| Detector | Total Notes | Note Recall (`±50 ms`) | Lick-Phrase Precision | **Lick-Phrase F1** |
|---|---:|---:|---:|---:|
| `basic_pitch` | 1,865 | `.5472` | `.2849` | `.3747` |
| `listening_model` (`r6`) | 1,278 | `.4642` | `.4440` | `.4539` |
| **`kong` (`ens_all3 + r4`)** | **722** | **`.4906`** | **`.6842`** | **`.5714`** |
