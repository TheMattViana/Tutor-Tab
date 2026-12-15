# TutorTab - CSE 587 Final Submission (Code, Data & Paper)

Author: Matheus Mesquita Viana (mmv5513@psu.edu)

Live Interactive Demo (GitHub Pages): https://themattviana.github.io/Tutor-Tab/
Repository: https://github.com/TheMattViana/Tutor-Tab

## Contents
- `paper/`: Complete ACL LaTeX source (`acl.tex`, `custom.bib`, `generate_figures.py`, `figure/`, and compiled `TutorTab_Final_Report.pdf`).
- `src/`, `scripts/`, `schema/`, `tests/`: Core TutorTab RQ1/RQ2 spoken extraction, audio pitch-check, and video grounding pipeline.
- `modules/cloud_ft/`: Kong piano-to-guitar fine-tuning, Demucs band-mix augmentation, and held-out test evaluation scripts.
- `modules/playing_model/`: Kong-embedding string probe + 3-seed BiGRU + learned HMM training and evaluation (`playing_model_r5`).
- `modules/arrange/`: End-to-end transcription pipeline, label-free commercial strum metric, and TutorTab Studio React/TypeScript web application.
- `data/`: Corpus manifests (`manifest.csv`, `songs.csv`). Following HowTo100M copyright practice, raw YouTube audio/video files and multi-GB model weights are excluded from this archive; video IDs and download scripts (`scripts/local_download.sh`) reconstruct audio locally.
- `results/`: All verified JSON and Markdown outputs backing every table and figure in the final report.

## Quick Reproduction
1. Environment: Python 3.11 (`pip install -r requirements-cloud.txt`; add `requirements-local.txt` for audio/Demucs/PyTorch).
2. Run unit tests: `PYTHONPATH=src pytest -q`
3. Regenerate paper figures & PDF:
   ```bash
   python paper/generate_figures.py
   cd paper && pdflatex acl.tex && bibtex acl && pdflatex acl.tex && pdflatex acl.tex
   ```
4. Launch TutorTab Studio locally:
   ```bash
   cd modules/arrange && python scripts/serve_app.py --port 8010
   ```
