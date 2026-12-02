"""Mixed dataset, step after tokenizza.py: validation file with the three sources in turn (added in v0.3).

tokenizza.py writes data/mix/bpe8192/valid_bpe_8192.bin as the three validation sets one after the other, so the first
4,096 stories (the ones every training run evaluates on) would all be TinyStories. This script rewrites that file with
the stories interleaved: story i of TinyStories, of SimpleStories, of Cosmopedia, for every i that exists in all three
sources; then the stories left over, source by source. The first 4,096 stories are then 1,366 + 1,365 + 1,365 story
openings (rows are truncated to 128 tokens when read). The concatenated file is kept as
valid_concatenato_bpe_8192.bin. Running it again rebuilds the same file.

    python data/mix/valida_alternata.py [--dir data/mix/bpe8192] [--out <file>]

Only numpy is needed. In the study this step was done by hand on 23 November 2026; this script reproduces that file
byte for byte (checked against its SHA-256).
"""
import argparse
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FONTI = ["tinystories", "simplestories", "cosmopedia"]
EOS = 0

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--dir", default=os.path.join(ROOT, "data", "mix", "bpe8192"))
ap.add_argument("--out", default=None, help="output file (default: <dir>/valid_bpe_8192.bin)")
a = ap.parse_args()


def storie(path):
    s = np.fromfile(path, dtype=np.uint16)
    fine = np.flatnonzero(s == EOS) + 1
    inizio = np.concatenate([[0], fine[:-1]])
    return [s[i:f] for i, f in zip(inizio, fine)]


parti = [storie(os.path.join(a.dir, f"valid_{f}_bpe_8192.bin")) for f in FONTI]
comuni = min(len(p) for p in parti)
ordine = [p[i] for i in range(comuni) for p in parti]      # in turn while all three sources have stories
for p in parti:                                             # then what is left, source by source
    ordine += p[comuni:]
tutto = np.concatenate(ordine).astype(np.uint16)
assert len(tutto) == sum(sum(len(x) for x in p) for p in parti)

out = a.out or os.path.join(a.dir, "valid_bpe_8192.bin")
if a.out is None:
    conc = os.path.join(a.dir, "valid_concatenato_bpe_8192.bin")
    if os.path.exists(out) and not os.path.exists(conc):
        os.replace(out, conc)                               # keep the concatenated version written by tokenizza.py
tutto.tofile(out + ".tmp")
os.replace(out + ".tmp", out)
print(f"{out}: {len(ordine)} stories ({', '.join(f'{f} {len(p)}' for f, p in zip(FONTI, parti))}), {len(tutto)} tokens; "
      f"the first {3 * comuni} alternate between the three sources", flush=True)
