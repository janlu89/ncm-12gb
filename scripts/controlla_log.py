"""Check the log of a run that was paused, interrupted or resumed (added in v0.3). No GPU, no model.

Reads <runs dir>/<run>/config.yaml and log.jsonl and reports:
- the history of the run: start, resume, pause and end events with their steps;
- whether every step that should be logged (every `train.log_every` steps) is present; steps logged more than once
  (a run that restarts from a checkpoint repeats the steps after it) are listed, and the LAST occurrence is taken as
  the final trajectory;
- the largest relative difference between the logged learning rate and the planned curve (cosine with warm-up, or
  warmup-stable-decay), allowing the logged value to belong to the neighbouring step;
- whether the validation loss ever rises between two consecutive evaluations;
- training time summed over the logged intervals (stories / measured throughput), which excludes pauses and the
  repeated steps, and the peak memory.
Exit code 1 if a logged step is missing or the learning rate is off the curve by more than 1e-6 (relative).

    python -I scripts/controlla_log.py <run> [<run> ...] [--runs-dir results/runs]
"""
import argparse
import json
import math
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run", nargs="+")
ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"),
                help="folder with the runs (default: runs/; the published records are in results/runs)")
a = ap.parse_args()


def lr_previsto(t, s):
    steps, w, lr, lo = int(t["steps"]), int(t["warmup"]), float(t["lr"]), float(t["min_lr"])
    if s < w:
        return lr * s / w
    if t.get("schedule", "cosine") == "wsd":
        d = int(t.get("decay_steps", 0) or 0)
        return lr if s < steps - d or d == 0 else lr + (lo - lr) * (s - (steps - d)) / d
    return lo + 0.5 * (lr - lo) * (1 + math.cos(math.pi * (s - w) / max(1, steps - w)))


errori = 0
for run in a.run:
    d = os.path.join(a.runs_dir, run)
    t = yaml.safe_load(open(os.path.join(d, "config.yaml"), encoding="utf-8"))["train"]
    ev = [json.loads(x) for x in open(os.path.join(d, "log.jsonl"), encoding="utf-8") if x.strip()]
    steps, ogni, batch = int(t["steps"]), int(t["log_every"]), int(t["micro_batch"]) * int(t["accum"])
    print(f"== {run}\n   {steps:,} steps x {batch}, logged every {ogni}")
    for e in ev:
        if e["event"] in ("start", "resume", "paused", "done"):
            print(f"   {e['time']}  {e['event']:7s} step {e.get('step', 0):>7,}  {e.get('reason', '')}")
    train = [e for e in ev if e["event"] == "train"]
    finale = {e["step"]: e for e in train}                      # last occurrence of each step
    attesi = set(range(ogni, steps + 1, ogni))
    mancanti = sorted(attesi - set(finale))
    conta = {}
    for e in train:
        conta[e["step"]] = conta.get(e["step"], 0) + 1
    doppi = sorted(s for s, n in conta.items() if n > 1)
    print(f"   logged steps: {len(finale):,} distinct of {len(attesi):,} expected; missing: {mancanti[:10] or 'none'}; "
          f"logged more than once (repeated after a restart): {doppi or 'none'}")
    scarto = max(min(abs(e["lr"] - lr_previsto(t, s + k)) / max(lr_previsto(t, s + k), 1e-12) for k in (0, -1, 1))
                 for s, e in finale.items())
    print(f"   learning rate: largest relative distance from the planned curve {scarto:.1e}")
    val = {e["step"]: e["val_loss"] for e in ev if e["event"] == "eval" and "val_loss" in e}
    vs = [val[s] for s in sorted(val)]
    salite = [s for s, x, y in zip(sorted(val)[1:], vs, vs[1:]) if y > x]
    if vs:
        print(f"   validation loss: {len(vs)} evaluations, {vs[0]:.4f} -> {vs[-1]:.4f}; it rises at steps: {salite or 'none'}")
    secondi = sum(ogni * batch / e["seq_per_s"] for e in finale.values() if e.get("seq_per_s"))
    print(f"   training time over the logged intervals: {secondi / 3600:.1f} h ({steps * batch / secondi:.0f} texts/s); "
          f"peak memory allocated by PyTorch {max(e.get('peak_vram_gb', 0) for e in train):.1f} GiB")
    if mancanti or scarto > 1e-6:
        errori += 1
sys.exit(1 if errori else 0)
