"""Misure aggiuntive sui tre generatori lunghi della v0.3 (2026-11-30). Solo valutazione, nessun training.

1. Loss di validazione per sorgente (inizi di storia) dei generatori finali, con la stessa formula del training
   (teacher forcing pulito, FP32): per NOI e PONTE sui tre file valid_<fonte> del mix (stesso spazio di codici, quindi
   confrontabili tra loro); per LORO sulla validazione TinyStories.
2. "Pavimento" del tokenizer: testo vero codificato e decodificato con ciascun tokenizer (senza generatore), poi
   Gen. PPL con GPT-2 large come nella valutazione; più token giusti e storie ricostruite alla perfezione.

Uso: python -u -I evaluation/analisi_v03.py   ->  evaluation/results/analisi_v03.json
"""
import json
import math
import os
import pickle
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from common.data import EOS_ID, PAD_ID, load_valid_rows  # noqa: E402
from generator.stage2 import build  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "third_party", "ncm"))
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from evaluation.gen_ppl import generation_perplexity  # noqa: E402  (third_party/ncm/evaluation)

P = "gen-mytok12std-dati-rv-mix-480000x256_5529600_43200x128_c50_lr1e-3_flex"
RUNS = {"NOI": P + "_s42", "PONTE": P + "_ts-inizi_s42", "LORO": "gen-tokuff_5529600_43200x128_c50_lr1e-3_flex_s42"}
MIX = os.path.join(ROOT, "data", "mix", "bpe8192")
TS = os.path.join(ROOT, "data", "raw", "tinystories")
N_VAL, N_PAV = 2048, 1280
ris = {"val_per_fonte": {}, "pavimento": {}}


def entropia(ids):
    c, m = Counter(ids), len(ids)
    return -sum(v / m * math.log(v / m) for v in c.values()) if m else 0.0


@torch.no_grad()
def val(s, righe, bs=32):
    L0 = s.levels[0]
    tot = torch.zeros(len(s.seg), dtype=torch.float64)
    ok = torch.zeros(len(s.seg), dtype=torch.float64)
    n = 0
    for i in range(0, len(righe), 256):
        idx_all = s.encode(righe[i:i + 256].cuda())
        for j in range(0, len(idx_all), bs):
            idx = idx_all[j:j + bs]
            with torch.autocast("cuda", enabled=False):
                nll, logits = s.per_code_nll(s.net, s.inputs_from_idx(idx), idx[:, L0:])
            pred = logits.argmax(-1)
            for k, (a, b) in enumerate(s.seg):
                tot[k] += nll[:, a:b].sum().item()
                ok[k] += (pred[:, a:b] == idx[:, L0:][:, a:b]).sum().item()
            n += len(idx)
    cnt = torch.tensor([n * (b - a) for a, b in s.seg], dtype=torch.float64)
    return {"val_loss": round(float(tot.sum() / cnt.sum()), 4), "per_livello": [round(float(x), 3) for x in tot / cnt],
            "acc_per_livello": [round(float(x), 4) for x in ok / cnt], "storie": n}


@torch.no_grad()
def pavimento(s, righe, voc, lm, tok):
    testi, ids_ric, giusti, perfette, tot_tok = [], [], 0, 0, 0
    for i in range(0, len(righe), 128):
        x = righe[i:i + 128].cuda()
        idx = s.encode(x)
        _, zl = s.vq.idx_to_zhats(idx, return_zlevels=True)
        y = s.vqvae.decoder(zl[-1]).argmax(-1)
        for a, b in zip(x.tolist(), y.tolist()):
            m = [t != PAD_ID for t in a]
            eq = [p == q for p, q, k in zip(a, b, m) if k]
            giusti += sum(eq)
            tot_tok += len(eq)
            perfette += all(eq)
            if EOS_ID in b:
                b = b[:b.index(EOS_ID)]
            b = [t for t in b if t > 1]
            ids_ric.append(b)
            testi.append(b"".join(voc[t] for t in b).decode("utf-8", errors="replace"))
    ppl = []
    for g in range(5):
        tt = [t for t in testi[g * 256:(g + 1) * 256] if t.strip()]
        ppl.append(float(generation_perplexity(lm, tok, [""] * len(tt), tt, batch_size=32).mean_ppl))
    return {"genppl": round(float(np.mean(ppl)), 2), "std": round(float(np.std(ppl, ddof=1)), 2),
            "entropia": round(float(np.mean([entropia(i) for i in ids_ric if i])), 4),
            "token_giusti": round(giusti / tot_tok, 5), "storie_perfette": round(perfette / len(righe), 4), "storie": len(righe)}


REF = os.path.join(ROOT, "evaluation", "ref_models", "gpt2-large")
gtok = AutoTokenizer.from_pretrained(REF)
glm = AutoModelForCausalLM.from_pretrained(REF).cuda().eval()
voc_mix = pickle.load(open(os.path.join(ROOT, "data", "mix", "bpe", "bpe_vocab_8192.pickle"), "rb"))
voc_uff = pickle.load(open(os.path.join(ROOT, "artifacts", "tinystories", "bpe_vocab_8192.pickle"), "rb"))
fatto_pav = set()
for nome, run in RUNS.items():
    t0 = time.time()
    d = os.path.join(ROOT, "runs", run)
    cfg = OmegaConf.load(os.path.join(d, "config.yaml"))
    s = build(cfg)
    s.net.load_state_dict(torch.load(os.path.join(d, "export", "generator.pt"), map_location="cuda")["model"], strict=True)
    s.net.eval()
    ris["val_per_fonte"][nome] = {}
    if nome == "LORO":
        insiemi = {"tinystories": (TS, "valid_bpe_8192")}
    else:
        insiemi = {f: (MIX, f"valid_{f}_bpe_8192") for f in ("tinystories", "simplestories", "cosmopedia")}
    for f, (cartella, prefisso) in insiemi.items():
        righe = load_valid_rows(cartella, 128, N_VAL, prefix=prefisso)
        ris["val_per_fonte"][nome][f] = val(s, righe)
        print(f"[val] {nome} su {f}: {ris['val_per_fonte'][nome][f]['val_loss']}", flush=True)
    chiave = "ufficiale" if nome == "LORO" else "nostro_mix"
    if chiave not in fatto_pav:
        fatto_pav.add(chiave)
        ris["pavimento"][chiave] = {}
        for f, (cartella, prefisso) in insiemi.items():
            righe = load_valid_rows(cartella, 128, N_PAV, prefix=prefisso)
            ris["pavimento"][chiave][f] = pavimento(s, righe, voc_uff if nome == "LORO" else voc_mix, glm, gtok)
            print(f"[pavimento] {chiave} su {f}: {ris['pavimento'][chiave][f]}", flush=True)
    print(f"[{nome}] {time.time() - t0:.0f}s", flush=True)
    del s
    torch.cuda.empty_cache()
out = os.path.join(ROOT, "evaluation", "results", "analisi_v03.json")
json.dump({"data": time.strftime("%Y-%m-%d %H:%M:%S"), "n_val": N_VAL, "n_pavimento": N_PAV, **ris}, open(out, "w"), indent=2)
print("->", out, flush=True)
