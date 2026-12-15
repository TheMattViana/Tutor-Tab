"""Export a dev-chosen listening-model run for gta-arrange (config/transcribe.json `listening_model_run`).

    python scripts/listen_export.py --run r6_chw-s0 --name r6 [--thr f1]

Writes models/listening/export/<name>/ with
  best.pt          a copy of models/listening/<run>/best.pt (weights are gitignored; the folder lives in this worktree)
  thresholds.json  the run's thresholds.json with onset_thr replaced by the round-6 operating point (end-to-end F1
                   rule, outputs/cache/listening/select_f1.json) and the provenance fields below
  EXPORT.md        what a consumer must set
gta-arrange's ListeningModel calls <listening_model_code>/listen_model.detect_file(audio, run_dir), which reads exactly
best.pt + thresholds.json (onset_thr, frame_thr), and caches notes by the checkpoint's sha256, so a new export in the
same folder is picked up automatically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "models/listening"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--thr", default="f1", help="'f1' (round-6 rule) or a number")
    a = ap.parse_args()
    src = M / a.run
    th = json.loads((src / "thresholds.json").read_text())
    if a.thr == "f1":
        sel = json.loads((ROOT / "outputs/cache/listening/select_f1.json").read_text())
        thr = float(sel["runs"][a.run]["onset_thr_f1rule"])
        rule = sel["rule"]
    else:
        thr, rule = float(a.thr), "given on the command line"
    out = M / "export" / a.name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "best.pt", out / "best.pt")
    sha = hashlib.sha256((out / "best.pt").read_bytes()).hexdigest()
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    th.update(onset_thr=thr, onset_thr_recall_rule=th.get("onset_thr"), source_run=a.run, export_name=a.name,
              operating_point_rule=rule, weights_sha256=sha, code_commit_at_export=commit)
    th["onset_thr"] = thr
    (out / "thresholds.json").write_text(json.dumps(th, indent=1))
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from tutortab import listen_data as ld
    lo, hi = int(ld.MIDI_LO), int(ld.MIDI_LO + ld.N_PITCH - 1)
    (out / "EXPORT.md").write_text(f"""# Listening model export `{a.name}`

Source run: `models/listening/{a.run}` (gta-listen, branch claude/listening-model, commit {commit}).
Weights sha256: `{sha}`. Output range MIDI {lo}-{hi}.
Operating point: onset {thr}, frame {th['frame_thr']} ({rule}).

## What a consumer sets (gta-arrange `config/transcribe.json`)

```json
"detector": "listening_model",
"listening_model_run": "../gta-listen/models/listening/export/{a.name}",
"listening_model_code": "../gta-listen/src/tutortab"
```

- `listening_model_code` must be a gta-listen checkout at commit {commit} or later on claude/listening-model
  (`listen_model.detect_file`, `listen_data.decode`; MIDI_LO = {lo}). The code is imported from that folder, not copied.
- `best.pt` is not in git: it exists only in this worktree's `models/listening/export/{a.name}/`.
- Notes are cached by the checkpoint sha256 prefix (`listening_model-{sha[:16]}`), so the app re-detects on first use.
- Thresholds are read from `thresholds.json` (`onset_thr`, `frame_thr`); `onset_thr_recall_rule` keeps the old
  recall-rule point for reference only.
""")
    print(out, thr, sha[:16])


if __name__ == "__main__":
    main()
