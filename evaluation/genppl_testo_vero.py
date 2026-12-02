"""Gen. PPL del testo vero (2026-11-24): stesso calcolo degli script ufficiali (eval_merge.py, metrica "genppl"), ma sui
pezzi veri del dataset invece che su testo generato. Serve da riferimento: quanto vale la Gen. PPL di un "generatore
perfetto" con gli stessi pezzi da 128 token.

Per ogni gruppo prende 1.280 pezzi (5 gruppi da 256, come i 5 seed della valutazione), li decodifica con il BPE del
dataset e li valuta con GPT-2 large; entropia unigramma media sui token BPE, come upstream.

Uso: python -I evaluation/genppl_testo_vero.py --dati data/mix/bpe8192 --bpe data/mix/bpe [--n 256]
Gruppi: per sorgente (tinystories / simplestories / cosmopedia) e tutto il mix, sia "inizi di storia" sia "pezzi a
caso" (quello che vede il generatore). Uscita: evaluation/results/genppl_testo_vero_<nome dati>.json
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "ncm"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from common.data import TrainStories  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dati", required=True)
ap.add_argument("--bpe", required=True, help="cartella con bpe_vocab_8192.pickle")
ap.add_argument("--n", type=int, default=256, help="pezzi per gruppo di valutazione (5 gruppi)")
ap.add_argument("--length", type=int, default=128)
a = ap.parse_args()

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from evaluation.gen_ppl import generation_perplexity  # noqa: E402  (third_party/ncm/evaluation)

REF = os.path.join(ROOT, "evaluation", "ref_models", "gpt2-large")
vocab = pickle.load(open(os.path.join(a.bpe, "bpe_vocab_8192.pickle"), "rb"))
dati = a.dati if os.path.isabs(a.dati) else os.path.join(ROOT, a.dati)
ha_fonti = os.path.exists(os.path.join(dati, "train_fonte.npy"))


def testo(ids):
    ids = [int(t) for t in ids]
    if 0 in ids:
        ids = ids[:ids.index(0)]
    return b"".join(vocab[t] for t in ids if t > 1).decode("utf-8", errors="replace"), [t for t in ids if t > 1]


def entropia(ids):
    c, m = Counter(ids), len(ids)
    return -sum(v / m * math.log(v / m) for v in c.values()) if m else 0.0


gruppi = [("tutto, pezzi a caso", {}), ("tutto, inizi di storia", {"solo_inizi": True})]
if ha_fonti:
    for k, f in enumerate(("tinystories", "simplestories", "cosmopedia")):
        gruppi += [(f"{f}, inizi di storia", {"solo_fonte": k, "solo_inizi": True}), (f"{f}, pezzi a caso", {"solo_fonte": k})]

tok = AutoTokenizer.from_pretrained(REF)
lm = AutoModelForCausalLM.from_pretrained(REF).cuda().eval()
ris = {}
for nome, opz in gruppi:
    t0 = time.time()
    ds = TrainStories(dati, a.length, seed=4242, **opz)
    ppl, ent = [], []
    for g in range(5):
        righe = ds.next_batch(a.n).numpy()
        coppie = [testo(r) for r in righe]
        testi = [t for t, _ in coppie if t.strip()]
        with torch.no_grad():
            ppl.append(float(generation_perplexity(lm, tok, [""] * len(testi), testi, batch_size=32).mean_ppl))
        ent.append(float(np.mean([entropia(i) for _, i in coppie if i])))
    ris[nome] = {"genppl": round(float(np.mean(ppl)), 2), "std": round(float(np.std(ppl, ddof=1)), 2),
                 "entropia": round(float(np.mean(ent)), 4), "per_gruppo": [round(x, 2) for x in ppl], "pezzi": 5 * a.n}
    print(f"[testo vero] {nome}: Gen. PPL {ris[nome]['genppl']:.2f} ± {ris[nome]['std']:.2f}, entropia "
          f"{ris[nome]['entropia']:.3f} ({time.time() - t0:.0f}s)", flush=True)
out = os.path.join(ROOT, "evaluation", "results", f"genppl_testo_vero_{os.path.basename(dati.rstrip('/'))}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump({"dati": a.dati, "bpe": a.bpe, "ref_model": REF, "risultati": ris, "data": time.strftime("%Y-%m-%d %H:%M:%S")},
          open(out, "w"), indent=2, ensure_ascii=False)
print("->", out, flush=True)
