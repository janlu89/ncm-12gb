"""Statistics of the generated samples of one or more runs (v0.3). No GPU, no model: it only reads the 1,280 samples
that evaluation/gen_ppl_run.py leaves in runs/<run>/eval/genppl/shard_0.pkl (written by the upstream eval_shard.py).

For each run:
- fine_prima_di_128: fraction of samples in which the model emits an end-of-text (0) or padding (1) token before
  position 128, i.e. the story ends early; lunghezza_media: mean number of tokens before that point;
- testo_sotto_127_token: fraction of samples whose decoded text, encoded again, has fewer than 127 BPE tokens
  (a looser definition of "short sample");
- entropia: mean unigram entropy of the samples (the same quantity as in genppl.json), and the same for the
  full-length samples only and for the early-ending ones;
- parole_raddoppiate: fraction of words equal to the word before them ("the the"), over all samples.

    python -I evaluation/statistiche_campioni.py --run <run> [--run <run> ...] [--out <file.json>]

The shard is a pickle written by the evaluation of this same working copy: load only files you produced yourself.
"""
import argparse
import json
import math
import os
import pickle
import re
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", action="append", required=True, help="run name (repeatable)")
ap.add_argument("--runs-dir", default=os.path.join(ROOT, "runs"), help="folder that holds the runs")
ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results", "statistiche_campioni.json"))
a = ap.parse_args()

SPECIALI = (0, 1)   # end of text, padding


def entropia(ids):
    c, m = Counter(ids), len(ids)
    return -sum(v / m * math.log(v / m) for v in c.values()) if m else 0.0


def media(x):
    x = list(x)
    return sum(x) / len(x) if x else None


def arrot(x, n=4):
    return None if x is None else round(x, n)


ris = {}
for run in a.run:
    with open(os.path.join(a.runs_dir, run, "eval", "genppl", "shard_0.pkl"), "rb") as f:
        d = pickle.load(f)
    raw, toks, hyps = d["raw_ids"], d["toks"], d["hyps"]
    fine = [next((i for i, t in enumerate(r) if t in SPECIALI), len(r)) for r in raw]   # first EOS/PAD, or the full length
    piena = [f == len(r) for f, r in zip(fine, raw)]
    parole = doppie = 0
    for h in hyps:
        w = re.findall(r"[A-Za-z']+", h.lower())
        parole += len(w)
        doppie += sum(1 for x, y in zip(w, w[1:]) if x == y)
    ris[run] = {
        "campioni": len(raw),
        "posizioni": len(raw[0]),
        "fine_prima_di_128": arrot(media(not p for p in piena)),
        "lunghezza_media": arrot(media(fine), 1),
        "testo_sotto_127_token": arrot(media(len(t) < 127 for t in toks)),
        "entropia": arrot(media(entropia(t) for t in toks if t)),
        "entropia_campioni_interi": arrot(media(entropia(t) for t, p in zip(toks, piena) if p and t)),
        "entropia_campioni_corti": arrot(media(entropia(t) for t, p in zip(toks, piena) if not p and t)),
        "parole": parole,
        "parole_raddoppiate": arrot(doppie / max(1, parole)),
    }
    r = ris[run]
    print(f"{run}\n   ends before 128: {r['fine_prima_di_128']:.1%} · mean length {r['lunghezza_media']} · entropy "
          f"{r['entropia']} (full-length samples {r['entropia_campioni_interi']}) · doubled words "
          f"{r['parole_raddoppiate']:.2%}", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    json.dump({"data": time.strftime("%Y-%m-%d %H:%M:%S"), "risultati": ris}, f, indent=2)
print("->", os.path.relpath(a.out, ROOT) if os.path.abspath(a.out).startswith(ROOT) else a.out, flush=True)
