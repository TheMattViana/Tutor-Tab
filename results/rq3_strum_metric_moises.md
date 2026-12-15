# Strum metric (label-free), non-test originals

Input: guitar_plus_other (htdemucs_6s) + tuning_normalize. Bars: chord-bearing bars from the chord model (all non-N; 'confident' = chord confidence >= 0.3). Coverage = share of the chord's pitch classes with frame prob > thr; non-chord = same for the other pitch classes; diff = coverage - non-chord (note level: pitch classes among the bar's decoded notes). Mean over recordings, 95% bootstrap CI over recordings.

Selection rule (fixed before any test-side recording was looked at): primary = mean over recordings of note-level (chord-tone coverage - non-chord coverage) of the notes each preset decodes at its operating point, all chord-bearing bars; highest wins; within 0.01 of the best = tied -> fewer checkpoints, then higher primary (revised from frame diff at thr 0.5 / at op after 3 non-test recordings showed frame probabilities are not comparable across checkpoints; no test data seen). **Chosen: `sep_v2_mun_s0`** (tied set: sep_v2_mun_s0).

## Summary (mean [95% CI])

### Note level (decoded notes at each preset's operating point; selection metric = note diff)

| preset | ckpts | op. point | note cov | note non | **note diff** | chord-tone share | notes/s | groups>=3 | note diff (conf. bars; recordings that have them) |
|---|---|---|---|---|---|---|---|---|---|
| sep_v2_s0 | 1 | 0.15/0.7 cap 0.35 | 0.394 [0.261, 0.530] | 0.119 [0.078, 0.162] | 0.275 [0.180, 0.374] | 0.617 [0.559, 0.671] | 2.038 [1.210, 3.002] | 0.131 [0.081, 0.184] | 0.361 [0.179, 0.535] |
| mix_v1_kong_s1 | 1 | 0.15/0.9999 cap 0.3 | 0.441 [0.294, 0.591] | 0.128 [0.081, 0.180] | 0.313 [0.208, 0.421] | 0.637 [0.593, 0.677] | 2.310 [1.293, 3.463] | 0.080 [0.033, 0.140] | 0.408 [0.219, 0.579] |
| sep_v2_mun_s0 | 1 | 0.175/0.7 cap 0.3 | 0.521 [0.373, 0.664] | 0.162 [0.113, 0.212] | 0.359 [0.258, 0.462] | 0.642 [0.597, 0.682] | 3.175 [2.014, 4.490] | 0.158 [0.088, 0.246] | 0.480 [0.278, 0.627] |
| sep_v2_mun_moises_s0 | 1 | 0.175/0.7 cap 0.3 | 0.443 [0.294, 0.595] | 0.132 [0.081, 0.189] | 0.311 [0.209, 0.418] | 0.652 [0.603, 0.697] | 2.557 [1.439, 3.841] | 0.149 [0.093, 0.213] | 0.436 [0.240, 0.606] |

Paired note diff minus the current default `sep_v2_s0` (mean [95% bootstrap CI over recordings], recordings better):

- mix_v1_kong_s1: +0.037 [+0.007, +0.073], 8/12
- sep_v2_mun_s0: +0.084 [+0.044, +0.132], 11/12
- sep_v2_mun_moises_s0: +0.036 [+0.009, +0.066], 7/12

Paired `sep_v2_mun_moises_s0` minus each preset (mean [95% bootstrap CI over recordings], better/worse or higher/lower):

- vs sep_v2_s0: note_diff +0.036 [+0.009, +0.066] (7/5); notes_per_s +0.519 [+0.103, +1.008] (8/3); share_groups3 +0.018 [-0.032, +0.061] (9/3); detector.notes_per_s +0.492 [+0.097, +0.954] (8/3); detector.median_dur_uncapped_s -0.005 [-0.014, -0.001] (2/10); detector.poly_op -0.021 [-0.075, +0.028] (6/6); detector.onset_p99 +0.026 [-0.011, +0.061] (8/4)
- vs mix_v1_kong_s1: note_diff -0.001 [-0.020, +0.020] (5/7); notes_per_s +0.247 [+0.044, +0.508] (9/3); share_groups3 +0.070 [+0.032, +0.112] (11/1); detector.notes_per_s +0.232 [+0.040, +0.490] (9/3); detector.median_dur_uncapped_s -0.056 [-0.127, +0.001] (4/8); detector.poly_op -11.888 [-17.933, -6.493] (2/10); detector.onset_p99 +0.058 [+0.030, +0.088] (11/1)
- vs sep_v2_mun_s0: note_diff -0.048 [-0.075, -0.023] (1/11); notes_per_s -0.618 [-0.897, -0.349] (1/11); share_groups3 -0.008 [-0.054, +0.038] (5/7); detector.notes_per_s -0.590 [-0.851, -0.330] (1/11); detector.median_dur_uncapped_s +0.004 [+0.000, +0.012] (7/4); detector.poly_op -0.013 [-0.048, +0.023] (6/6); detector.onset_p99 -0.060 [-0.092, -0.026] (2/10)

### Detector behaviour, whole recording (mean [95% CI] over recordings; median over recordings in parentheses)

| preset | notes/s | median dur (decoded) | median dur (uncapped) | frame poly @op | frame poly @.5 | onset p99 | onset p99.9 | onset prob at notes |
|---|---|---|---|---|---|---|---|---|
| sep_v2_s0 | 1.896 [1.172, 2.737] (1.726) | 0.021 [0.012, 0.035] (0.013) | 0.021 [0.012, 0.035] (0.013) | 0.165 [0.102, 0.235] (0.138) | 0.186 [0.118, 0.263] (0.159) | 0.375 [0.287, 0.457] (0.393) | 0.543 [0.464, 0.625] (0.554) | 0.299 [0.271, 0.328] (0.294) |
| mix_v1_kong_s1 | 2.157 [1.234, 3.241] (1.746) | 0.072 [0.012, 0.142] (0.012) | 0.072 [0.012, 0.142] (0.012) | 12.031 [6.694, 18.086] (11.444) | 36.919 [29.853, 43.644] (37.743) | 0.344 [0.272, 0.420] (0.346) | 0.470 [0.377, 0.568] (0.481) | 0.250 [0.223, 0.279] (0.248) |
| sep_v2_mun_s0 | 2.979 [1.915, 4.202] (2.349) | 0.012 [0.011, 0.013] (0.011) | 0.012 [0.011, 0.013] (0.011) | 0.156 [0.108, 0.205] (0.151) | 0.301 [0.219, 0.382] (0.312) | 0.462 [0.385, 0.536] (0.467) | 0.610 [0.537, 0.681] (0.617) | 0.322 [0.297, 0.348] (0.313) |
| sep_v2_mun_moises_s0 | 2.389 [1.392, 3.564] (1.823) | 0.016 [0.011, 0.024] (0.012) | 0.016 [0.011, 0.024] (0.012) | 0.143 [0.081, 0.212] (0.135) | 0.278 [0.166, 0.399] (0.281) | 0.401 [0.304, 0.497] (0.402) | 0.572 [0.475, 0.672] (0.620) | 0.313 [0.279, 0.348] (0.311) |

### Frame level (detector frame probabilities; 'op' = the preset's own frame threshold)

| preset | cov@op | non@op | diff@op | poly@op | cov@.5 | non@.5 | diff@.5 | poly@.5 | cov@.2 | non@.2 | diff@.2 | poly@.2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sep_v2_s0 | 0.034 [0.021, 0.046] | 0.006 [0.004, 0.008] | 0.028 [0.018, 0.039] | 0.168 [0.105, 0.239] | 0.038 [0.024, 0.052] | 0.006 [0.004, 0.009] | 0.032 [0.020, 0.044] | 0.190 [0.121, 0.267] | 0.046 [0.031, 0.062] | 0.008 [0.005, 0.010] | 0.039 [0.025, 0.052] | 0.231 [0.152, 0.317] |
| mix_v1_kong_s1 | 0.346 [0.215, 0.484] | 0.305 [0.180, 0.440] | 0.041 [0.025, 0.058] | 12.298 [6.906, 18.474] | 0.855 [0.789, 0.915] | 0.758 [0.632, 0.862] | 0.097 [0.048, 0.162] | 38.431 [31.138, 45.079] | 0.901 [0.855, 0.944] | 0.808 [0.691, 0.898] | 0.093 [0.040, 0.169] | 41.437 [34.773, 47.234] |
| sep_v2_mun_s0 | 0.031 [0.024, 0.039] | 0.005 [0.003, 0.006] | 0.027 [0.020, 0.034] | 0.144 [0.105, 0.181] | 0.062 [0.046, 0.076] | 0.009 [0.007, 0.012] | 0.052 [0.039, 0.065] | 0.292 [0.217, 0.363] | 0.136 [0.104, 0.164] | 0.021 [0.016, 0.026] | 0.115 [0.088, 0.140] | 0.676 [0.520, 0.825] |
| sep_v2_mun_moises_s0 | 0.034 [0.019, 0.051] | 0.004 [0.002, 0.006] | 0.030 [0.017, 0.045] | 0.148 [0.083, 0.220] | 0.063 [0.037, 0.092] | 0.008 [0.005, 0.012] | 0.055 [0.032, 0.081] | 0.287 [0.171, 0.416] | 0.135 [0.085, 0.189] | 0.019 [0.013, 0.026] | 0.116 [0.071, 0.164] | 0.658 [0.422, 0.916] |

## Per recording: note diff (note cov / note non), notes/s in chord bars

| recording | side | bars | sep_v2_s0 | mix_v1_kong_s1 | sep_v2_mun_s0 | sep_v2_mun_moises_s0 |
|---|---|---|---|---|---|---|
| gLlLc6WAijM | dev | 116 | 0.396 (0.65/0.25) 5.4/s | 0.462 (0.74/0.28) 6.5/s | 0.449 (0.76/0.31) 7.4/s | 0.427 (0.73/0.30) 6.7/s |
| svzR5_UEMTs | dev | 89 | 0.243 (0.27/0.03) 0.5/s | 0.438 (0.51/0.08) 1.1/s | 0.553 (0.71/0.16) 2.3/s | 0.380 (0.44/0.06) 1.0/s |
| 2fLn9Z1G_LE | train | 108 | 0.009 (0.01/0.01) 0.1/s | 0.008 (0.01/0.00) 0.0/s | 0.028 (0.04/0.01) 0.2/s | 0.009 (0.01/0.01) 0.1/s |
| vRcUufCKwOo | train | 98 | 0.247 (0.43/0.18) 2.3/s | 0.222 (0.39/0.16) 2.1/s | 0.243 (0.42/0.18) 2.4/s | 0.238 (0.41/0.17) 2.1/s |
| Ssz3IhhVvKk | train | 87 | 0.596 (0.79/0.19) 4.7/s | 0.608 (0.82/0.21) 4.8/s | 0.613 (0.85/0.23) 5.7/s | 0.595 (0.82/0.23) 5.5/s |
| zVOuRQPPdoo | train | 93 | 0.144 (0.26/0.11) 1.1/s | 0.142 (0.23/0.09) 0.8/s | 0.200 (0.32/0.12) 1.2/s | 0.111 (0.18/0.07) 0.7/s |
| pRbEJ32Bnts | train | 84 | 0.528 (0.71/0.18) 2.9/s | 0.610 (0.87/0.26) 4.8/s | 0.614 (0.93/0.32) 6.7/s | 0.595 (0.88/0.28) 5.2/s |
| -DQdB7dTm1A | train | 140 | 0.278 (0.39/0.12) 2.1/s | 0.311 (0.44/0.13) 2.1/s | 0.427 (0.57/0.15) 4.2/s | 0.402 (0.54/0.14) 3.6/s |
| ycLCPLQcuuE | train | 177 | 0.038 (0.06/0.02) 0.3/s | 0.103 (0.14/0.03) 0.4/s | 0.160 (0.23/0.07) 1.1/s | 0.088 (0.12/0.03) 0.4/s |
| uSquiIVLhrQ | train | 214 | 0.193 (0.25/0.05) 1.2/s | 0.234 (0.29/0.06) 1.5/s | 0.302 (0.38/0.08) 2.4/s | 0.225 (0.28/0.05) 1.6/s |
| 4rYcyh2GOrk | train | 231 | 0.192 (0.30/0.10) 1.3/s | 0.158 (0.20/0.05) 0.6/s | 0.246 (0.37/0.13) 2.0/s | 0.182 (0.25/0.07) 0.9/s |
| PDLFoKwTtk4 | train | 145 | 0.440 (0.62/0.18) 2.5/s | 0.459 (0.65/0.19) 2.7/s | 0.471 (0.65/0.18) 2.6/s | 0.486 (0.68/0.19) 2.9/s |

## Per recording: detector notes/s, median duration uncapped (ms), frame poly @op, onset p99 (auto route)

| recording | auto route (band ratio) | sep_v2_s0 | mix_v1_kong_s1 | sep_v2_mun_s0 | sep_v2_mun_moises_s0 |
|---|---|---|---|---|---|
| gLlLc6WAijM | auto_band_guitar_plus_other (0.66) | 5.24/s, 66 ms, 0.33, 0.53 | 6.29/s, 175 ms, 15.68, 0.55 | 7.15/s, 13 ms, 0.22, 0.62 | 6.50/s, 14 ms, 0.29, 0.61 |
| svzR5_UEMTs | auto_band_guitar_plus_other (0.547) | 0.49/s, 12 ms, 0.10, 0.22 | 1.14/s, 10 ms, 0.02, 0.26 | 2.22/s, 10 ms, 0.12, 0.40 | 0.96/s, 11 ms, 0.18, 0.27 |
| 2fLn9Z1G_LE | auto_band_guitar_plus_other (2.102) | 0.07/s, 11 ms, 0.01, 0.07 | 0.05/s, 11 ms, 11.48, 0.10 | 0.17/s, 9 ms, 0.03, 0.17 | 0.07/s, 9 ms, 0.03, 0.07 |
| vRcUufCKwOo | auto_band_guitar_plus_other (1.072) | 2.24/s, 11 ms, 0.12, 0.41 | 2.01/s, 13 ms, 6.69, 0.34 | 2.30/s, 12 ms, 0.16, 0.44 | 2.08/s, 12 ms, 0.09, 0.38 |
| Ssz3IhhVvKk | auto_band_guitar_plus_other (0.714) | 3.50/s, 64 ms, 0.22, 0.50 | 3.75/s, 11 ms, 0.37, 0.47 | 4.37/s, 15 ms, 0.33, 0.54 | 4.24/s, 60 ms, 0.26, 0.60 |
| zVOuRQPPdoo | auto_band_guitar_plus_other (1.785) | 1.07/s, 11 ms, 0.04, 0.29 | 0.82/s, 294 ms, 13.74, 0.22 | 1.21/s, 10 ms, 0.08, 0.30 | 0.68/s, 10 ms, 0.00, 0.24 |
| pRbEJ32Bnts | auto_band_guitar_plus_other (1.449) | 2.75/s, 14 ms, 0.23, 0.50 | 4.52/s, 10 ms, 0.08, 0.53 | 6.24/s, 12 ms, 0.28, 0.65 | 4.87/s, 13 ms, 0.36, 0.62 |
| -DQdB7dTm1A | auto_band_guitar_plus_other (0.602) | 2.12/s, 15 ms, 0.42, 0.57 | 2.10/s, 13 ms, 21.19, 0.38 | 4.12/s, 11 ms, 0.18, 0.60 | 3.59/s, 13 ms, 0.22, 0.56 |
| ycLCPLQcuuE | auto_band_guitar_plus_other (0.282) | 0.28/s, 14 ms, 0.10, 0.16 | 0.42/s, 13 ms, 17.47, 0.24 | 1.05/s, 12 ms, 0.09, 0.37 | 0.41/s, 12 ms, 0.03, 0.25 |
| uSquiIVLhrQ | auto_band_guitar_plus_other (0.427) | 1.22/s, 12 ms, 0.04, 0.37 | 1.48/s, 291 ms, 38.40, 0.35 | 2.40/s, 11 ms, 0.05, 0.52 | 1.57/s, 12 ms, 0.05, 0.42 |
| 4rYcyh2GOrk | auto_band_guitar_plus_other (0.467) | 1.33/s, 12 ms, 0.22, 0.38 | 0.64/s, 11 ms, 7.83, 0.23 | 1.95/s, 11 ms, 0.14, 0.42 | 0.89/s, 10 ms, 0.01, 0.28 |
| PDLFoKwTtk4 | auto_band_guitar_plus_other (1.247) | 2.43/s, 14 ms, 0.15, 0.50 | 2.66/s, 12 ms, 11.40, 0.46 | 2.57/s, 13 ms, 0.18, 0.50 | 2.81/s, 15 ms, 0.19, 0.51 |
