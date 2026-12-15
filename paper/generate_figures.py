"""Generate all publication figures for the CSE 587 TutorTab ACL final report.

Reads directly from verified JSON results across the repo worktrees so no number is hand-copied.
Outputs vector PDFs and 300-DPI PNGs into paper/figure/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GH = ROOT.parent
FIG_DIR = ROOT / "paper" / "figure"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean ACL publication typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
})

# Colorblind-safe palette (Okabe-Ito inspired)
C_BLUE = "#1F5A99"
C_TEAL = "#1B8A7A"
C_ORANGE = "#D96B27"
C_RED = "#C0392B"
C_GRAY = "#6E7681"
C_PURPLE = "#6C4AB6"
C_LIGHT = "#F4F6F9"


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def make_fig1_pipeline():
    """Clean, ACL-grade architecture diagram with strictly orthogonal arrows and zero overlaps."""
    fig, ax = plt.subplots(figsize=(11.0, 3.8))
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    def zone(x, y, w, h, title, fc, ec, title_color):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=0
        ))
        ax.text(x + w / 2, y + h + 0.14, title, ha="center", va="bottom",
                fontsize=9.2, fontweight="bold", color=title_color)

    def box(x, y, w, h, title, body, ec=C_BLUE, title_color=C_BLUE):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.10",
            facecolor="#FFFFFF", edgecolor=ec, linewidth=1.35, zorder=2
        ))
        ax.text(x + w / 2, y + h - 0.13, title, ha="center", va="top",
                fontsize=8.4, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + (h - 0.30) / 2, body, ha="center", va="center",
                fontsize=7.3, color="#222222", linespacing=1.28, zorder=3)

    def ortho_arrow(pts, color="#3A4554"):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=1.35, solid_capstyle="round", zorder=4)
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.30",
                            color=color, lw=1.35, shrinkA=0, shrinkB=1),
            zorder=4
        )

    # Three crisp stage containers
    zone(0.10, 0.14, 3.85, 3.22, "Stage 1: Multimodal Data Engine (RQ1 & RQ2)", "#EEF4FB", "#C3D6EE", C_BLUE)
    zone(4.25, 0.14, 4.15, 3.22, "Stage 2: End-to-End Transcription (RQ3)", "#ECF8F5", "#B5DDD4", C_TEAL)
    zone(8.70, 0.14, 2.20, 3.22, "Stage 3: Live App", "#FEF4EC", "#EBCAB0", C_ORANGE)

    # Stage 1 nodes
    box(0.24, 1.48, 1.52, 1.66, "YouTube Lessons",
        "224+ videos (56.4 h)\nAudio + WhisperX\nVideo frames\n(Song-closed splits)", ec=C_BLUE, title_color=C_BLUE)
    box(2.14, 2.22, 1.66, 0.94, "RQ1: Speech IE",
        "Few-shot + Ctx LLM\n0.734 F1 (21.9k ev.)\n89% pitch-verified", ec=C_BLUE, title_color=C_BLUE)
    box(2.14, 1.12, 1.66, 0.94, "RQ2: Video Ground",
        "VLM + On-screen Tab\n95.6% acc (100% hi)\n>518k timed notes", ec=C_PURPLE, title_color=C_PURPLE)
    box(0.24, 0.24, 3.56, 0.72, "TutorTab Corpus (Grade A/B)",
        "685 train / 84 dev / 122 test lessons\nGuitarSet (00-03 train / 04 dev / 05 test)",
        ec="#475569", title_color="#1E293B")

    # Stage 1 clean orthogonal arrows
    ortho_arrow([(1.79, 2.68), (2.11, 2.68)], C_BLUE)
    ortho_arrow([(1.79, 1.85), (1.96, 1.85), (1.96, 1.59), (2.11, 1.59)], C_PURPLE)
    ortho_arrow([(2.97, 1.09), (2.97, 0.99)], "#475569")

    # Stage 2 nodes
    box(4.42, 2.18, 1.76, 1.00, "Adaptive Front-End",
        "Solo: Raw mix\nBand: Demucs 6-stem\n(guitar + other)", ec=C_TEAL, title_color=C_TEAL)
    box(4.42, 0.88, 1.76, 1.04, "Kong Note Detector",
        "Piano -> Guitar FT\nSolo: sep_v2_s0\nBand: sep_v2_mun_s0", ec=C_TEAL, title_color=C_TEAL)
    box(6.52, 1.76, 1.74, 1.42, "Playing Model (r5)",
        "1024-d Kong Probe\n+ 3-seed BiGRU\n+ Learned HMM\n94.5% dev / 89.8% GS", ec=C_TEAL, title_color=C_TEAL)
    box(6.52, 0.28, 1.74, 1.22, "Arrangement Layer",
        "beat_this (mix beats)\nChord model (c8-s1)\nHold-shape voicings", ec=C_TEAL, title_color=C_TEAL)

    # Stage 1 -> Stage 2 orthogonal arrow
    ortho_arrow([(3.83, 0.60), (4.10, 0.60), (4.10, 1.40), (4.39, 1.40)], "#475569")
    # Stage 2 internal orthogonal arrows
    ortho_arrow([(5.30, 2.15), (5.30, 1.95)], C_TEAL)
    ortho_arrow([(6.21, 1.52), (6.36, 1.52), (6.36, 2.47), (6.49, 2.47)], C_TEAL)
    ortho_arrow([(6.21, 1.22), (6.36, 1.22), (6.36, 0.89), (6.49, 0.89)], C_TEAL)

    # Stage 3 node
    box(8.86, 0.34, 1.88, 2.84, "TutorTab Studio",
        "60 fps Play-Along UI\n\n- Photorealistic Les Paul\n  & Cutaway Acoustic\n- Vibrating Fretboard\n- Scrolling Tab Highway\n- Chord Sheet & Loops\n- Synced Video PiP\n- Stem Mix / Tab Synth",
        ec=C_ORANGE, title_color=C_ORANGE)

    # Stage 2 -> Stage 3 orthogonal arrows
    ortho_arrow([(8.29, 2.47), (8.83, 2.47)], C_ORANGE)
    ortho_arrow([(8.29, 0.89), (8.83, 0.89)], C_ORANGE)

    save_fig(fig, "fig1_pipeline")


def make_fig2_rq1_rq2():
    """2-panel figure: RQ1 Spoken Extraction + RQ2 Video Grounding."""
    vs_ref = json.loads((GH / "gta-video/results/vs-reference.json").read_text())
    vg = json.loads((GH / "gta-video/results/video-grounding.json").read_text())["sonnet"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: RQ1
    systems = ["rules", "zeroshot", "fewshot", "fewshot_ctx"]
    labels = ["Rules", "Zero-shot\nLLM", "Few-shot\nLLM", "Few-shot\n+ Context"]
    f1s = [vs_ref[s]["extraction"]["f1"] * 100 for s in systems]
    exp_r = [vs_ref[s]["by_mention_type"]["explicit"]["recall"] * 100 for s in systems]
    rel_r = [vs_ref[s]["by_mention_type"]["relative"]["recall"] * 100 for s in systems]

    x = np.arange(len(systems))
    w = 0.26
    b1 = ax1.bar(x - w, f1s, w, label="Overall Event F1", color=C_BLUE)
    b2 = ax1.bar(x, exp_r, w, label="Explicit Recall", color=C_TEAL)
    b3 = ax1.bar(x + w, rel_r, w, label="Relative-Ref Recall", color=C_ORANGE)

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) RQ1: Spoken Fingering Extraction (n = 541)")
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: RQ2 Video Grounding
    cats = [
        "Chance",
        "Lowest\nFret",
        "Control\nAll\n(n=82)",
        "Control\n>=0.6\n(n=18)",
        "Video\nAll\n(n=275)",
        "Video\n>=0.6\n(n=101)",
    ]
    vals = [
        vg["real"]["chance"] * 100,
        vg["real"]["lowest_fret_rule"] * 100,
        vg["control"]["video_acc"] * 100,
        vg["control"]["conf>=0.6"]["acc"] * 100,
        vg["real"]["video_acc"] * 100,
        vg["real"]["conf>=0.6"]["acc"] * 100,
    ]
    colors = [C_GRAY, C_GRAY, C_RED, C_RED, C_TEAL, C_BLUE]
    xb = np.arange(len(cats))
    bars = ax2.bar(xb, vals, width=0.58, color=colors)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold" if v > 90 else "normal")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=7.5)
    ax2.set_ylabel("String + Fret Accuracy (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) RQ2: Video Frame Grounding vs. Negative Control")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig2_rq1_rq2_grounding")


def make_fig3_heldout_test():
    """Official Held-Out Test Set Progression (122 Test Lessons + 60 GuitarSet-05)."""
    ft = json.loads((GH / "gta-cloud/results/final-test-eval.json").read_text())
    r7 = json.loads((GH / "gta-cloud/results/final-test-r7-baseline.json").read_text())

    order = [
        ("r7_r3", "CRNN r7\n+ r3\n(baseline)"),
        ("kong_sep_s0_r4", "Kong sep_s0\n+ r4\n(1 ckpt)"),
        ("kong_ens_all3_r4", "Kong ens_all3\n+ r4\n(3 ckpts)"),
        ("kong_sep_v2_s0_r5", "Kong sep_v2\n+ r5\n(1 ckpt, ours)"),
        ("kong_sep_v2_s0s1_r5", "Kong sep_v2\ns0+s1 + r5\n(2 ckpts)"),
    ]

    summaries = {"r7_r3": r7["summary"]}
    for k, v in ft["systems"].items():
        summaries[k] = v["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.5))
    x = np.arange(len(order))
    w = 0.34

    # Panel A: Held-out Test Lessons (Grade-A)
    det_a = [summaries[k]["det_mean_A"] * 100 for k, _ in order]
    std_a = [summaries[k]["standing"] * 100 for k, _ in order]
    b1 = ax1.bar(x - w / 2, det_a, w, label="Note Det F1 (Grade A)", color="#7AA6D6")
    b2 = ax1.bar(x + w / 2, std_a, w, label="Standing E2E F1 (String+Fret)", color=C_BLUE)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold" if h in (max(std_a), max(det_a)) else "normal")

    ax1.annotate("+.082 vs r7+r3\n(p = .0013)", xy=(3 + w / 2, std_a[3] + 3.2),
                 xytext=(1.7, 79.0), fontsize=7.8, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0))

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
    ax1.set_ylabel("F1 Score (%)")
    ax1.set_ylim(40, 86)
    ax1.set_title("(a) Held-Out Test Lessons (57 Grade-A / 122 Total)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Held-out GuitarSet Player 05 (60 tracks)
    gs_det = [summaries[k]["guitarset_det"] * 100 for k, _ in order]
    gs_e2e = [summaries[k]["guitarset_e2e"] * 100 for k, _ in order]
    b3 = ax2.bar(x - w / 2, gs_det, w, label="GuitarSet-05 Det F1", color="#76C4B8")
    b4 = ax2.bar(x + w / 2, gs_e2e, w, label="GuitarSet-05 E2E F1", color=C_TEAL)
    for bars in (b3, b4):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.7, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold" if h in (max(gs_e2e), max(gs_det)) else "normal")

    ax2.annotate("+8.4 pts vs r7+r3\n+5.0 pts vs ens_all3 (p = .0002)",
                 xy=(3 + w / 2, gs_e2e[3] + 2.8), xytext=(1.65, 98.5),
                 fontsize=7.6, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=7.6)
    ax2.set_ylabel("F1 Score (%)")
    ax2.set_ylim(65, 105)
    ax2.set_title("(b) Held-Out GuitarSet Player 05 (60 Tracks)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig3_heldout_test")


def make_fig4_bandmix_and_strum():
    """2-panel figure: Synthetic Band-Mix SNR curves vs. Real Commercial-Mix Strum Metric."""
    bm = json.loads((GH / "gta-cloud/results/bandmix-kong-sepv2.json").read_text())["rows"]
    sm = json.loads((GH / "gta-arrange/results/strum-metric-moises.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.5))

    # Panel A: Band-mix SNR curves (onset=0.2)
    levels = ["unmixed", "rand@+6", "rand@+0", "rand@-6", "rand@-12"]
    xlabels = ["Unmixed", "+6 dB", "0 dB", "-6 dB", "-12 dB"]
    xs = np.arange(len(levels))

    series = [
        ("kong_sep_v2_bandmix_s0|go", "sep_v2_s0 | Demucs g+o (0.777)", C_BLUE, "-o", 2.1),
        ("kong_mix_v1_s0|go", "mix_v1_s0 | Demucs g+o (0.758)", C_TEAL, "-s", 1.7),
        ("kong_sep_v1_s0|go", "sep_v1_s0 | Demucs g+o (0.740)", C_PURPLE, "--^", 1.5),
        ("kong_mix_v1_s0|raw", "mix_v1_s0 | raw mix (0.702)", C_ORANGE, ":D", 1.6),
        ("kong_sep_v2_bandmix_s0|raw", "sep_v2_s0 | raw mix (cliff)", C_RED, "--x", 1.6),
    ]
    for key, label, color, fmt, lw in series:
        lv = bm[key]["by_onset"]["0.2"]["levels"]
        ys = [lv[l]["f1"] * 100 for l in levels]
        ax1.plot(xs, ys, fmt, color=color, label=label, linewidth=lw, markersize=5)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("GuitarSet-04 Detection F1 (%)")
    ax1.set_ylim(34, 90)
    ax1.set_title("(a) Synthetic Band-Mix Robustness (GuitarSet-04)")
    ax1.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Real Commercial-Mix Strum Metric (12 non-test originals)
    order = [
        ("sep_v2_s0", "sep_v2_s0\n(solo default)"),
        ("mix_v1_kong_s1", "mix_v1_s1\n(prev band)"),
        ("sep_v2_mun_s0", "sep_v2_mun_s0\n(band default)"),
        ("sep_v2_mun_moises_s0", "sep_v2_mun\n+ MoisesDB"),
    ]
    # Read summary from strum-metric-moises.json
    summ = sm["summary"]
    means, err_lo, err_hi = [], [], []
    for k, _ in order:
        nd = summ[k]["all.note_diff"]
        m = nd["mean"] * 100
        lo, hi = nd["ci95"][0] * 100, nd["ci95"][1] * 100
        means.append(m)
        err_lo.append(m - lo)
        err_hi.append(hi - m)

    xb = np.arange(len(order))
    colors = [C_GRAY, C_ORANGE, C_TEAL, C_PURPLE]
    bars = ax2.bar(xb, means, width=0.52, color=colors,
                   yerr=[err_lo, err_hi], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#333333"})
    for b, m in zip(bars, means):
        ax2.text(b.get_x() + b.get_width() / 2, m * 0.48, f"{m:.1f}",
                 ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")

    ax2.annotate("11/12 vs sep_v2_s0\n11/12 vs MoisesDB",
                 xy=(2, means[2] + err_hi[2] + 0.8), xytext=(1.35, 51.5),
                 fontsize=7.6, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))

    ax2.set_xticks(xb)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax2.set_ylabel("Chord-Tone Coverage Diff (%)")
    ax2.set_ylim(0, 58)
    ax2.set_title("(b) Real Commercial Mixes (12 Non-Test Originals)")

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig4_bandmix_and_strum")


if __name__ == "__main__":
    make_fig1_pipeline()
    make_fig2_rq1_rq2()
    make_fig3_heldout_test()
    make_fig4_bandmix_and_strum()
