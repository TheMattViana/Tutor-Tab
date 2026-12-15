"""Band-mix round: per-seed comparison table (standing score, GuitarSet, band-mix summaries v3 / v1 / v2) and the
label-v3 rescore table. Reads finished eval / sweep files only; writes results/bandmix-compare.json + markdown.

    . outputs/cache/runlogs/env8.sh; $P scripts/bandmix_compare.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "outputs/cache/listening/eval_v2"
B = ROOT / "outputs/cache/bandmix"
RUNS = [f"r6_cleanAB-s{k}" for k in range(3)] + [f"r6_cleanAB_syn30v3-s{k}" for k in range(3)] + \
       ["r6_cleanAB_mix25-s0", "r6_cleanAB_mix25-s1", "r6_cleanAB_mix50-s0", "r6_cleanAB_big25-s0",
        "r6_cleanAB_syn30v3_big10-s0", "r6_cleanAB_syn30v3_big25-s0"]
# standing scores of the syn30v3 seeds as reported by claude/synth-data (not evaluated in this worktree)
EXTERNAL = {"r6_cleanAB_syn30v3-s0": 0.5043, "r6_cleanAB_syn30v3-s1": 0.4945, "r6_cleanAB_syn30v3-s2": 0.4841}


def audit(files, fix):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/listen_audit_table.py"), str(files), "--registry-fix", str(fix)],
                       capture_output=True, text=True, env=os.environ)
    c = [x.strip() for x in r.stdout.strip().splitlines()[-1].split("|")]
    return {"standing": float(c[1]), "pooled_A_n": c[2], "gs_e2e": float(c[-1])}


def summ(run, v):
    for f in ([B / f"sweep{'3' if v == 'v3' else ''}_{run}.json"] if v != "v2" else []) + \
             [ROOT / f"results/bandmix-sweep{'' if v == 'v1' else '-' + v}.json"]:
        if f.exists():
            d = json.loads(f.read_text())
            if run in d:
                return d[run]["summary"]["score"], d[run]["summary"]["onset_thr"]
    return None, None


def main():
    fix8 = ROOT / "outputs/cache/listening/time_fix_r8.json"
    fix9 = ROOT / "outputs/cache/listening/time_fix_r9.json"
    rows = {}
    for run in RUNS:
        f = E / f"dev_audit8_fix0_{run}.files.jsonl"
        row = audit(f, fix8) if f.exists() else {"standing": EXTERNAL.get(run), "gs_e2e": None, "source": "claude/synth-data"}
        for v in ("v3", "v1", "v2"):
            row[f"bandmix_{v}"], row[f"thr_{v}"] = summ(run, v)
        rows[run] = row
    resc = {}
    for det in ["r6_cleanAB-s1@0.93", "r6_cleanAB-s0@f1", "r6_cleanAB-s1@f1", "r6_cleanAB-s2@f1", "r6_cleanAB_syn30v3-s0@f1",
                "r6_cleanAB_syn30v3-s1@f1", "r6_cleanAB_syn30v3-s2@f1", "r6_cleanAB_mix25-s0@f1", "basic_pitch"]:
        f3 = E / f"dev_lab3_{det}.files.jsonl"
        base = det.replace("@f1", "")
        f2 = next((p for p in (E / f"dev_audit8_fix0_{det}.files.jsonl", E / f"dev_audit8_fix0_{base}.files.jsonl") if p.exists()), None)
        resc[det] = {"v2_refs": audit(f2, fix8) if f2 else {"standing": EXTERNAL.get(base)}, "v3_refs": audit(f3, fix9)}
    out = {"rows": rows, "label_v3_rescore": resc}
    (ROOT / "results/bandmix-compare.json").write_text(json.dumps(out, indent=1))
    f = lambda x: "-" if x is None else f"{x:.4f}"  # noqa: E731
    print("| run | standing | GS e2e | bandmix v3 (thr) | v1 | v2 (report-only) |\n|---|---|---|---|---|---|")
    for r, x in rows.items():
        print(f"| {r} | {f(x['standing'])} | {f(x['gs_e2e'])} | {f(x['bandmix_v3'])} ({x['thr_v3']}) | {f(x['bandmix_v1'])} | {f(x['bandmix_v2'])} |")
    print("\n| detector | standing v2 refs | v3 refs | GS v2 | GS v3 |\n|---|---|---|---|---|")
    for d, x in resc.items():
        a, b = x["v2_refs"], x["v3_refs"]
        print(f"| {d} | {f(a.get('standing'))} | {f(b['standing'])} | {f(a.get('gs_e2e'))} | {f(b['gs_e2e'])} |")


if __name__ == "__main__":
    main()
