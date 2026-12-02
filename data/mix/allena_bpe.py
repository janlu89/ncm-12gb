"""Passo 3 del mix (2026-11-23): vocabolario BPE nuovo da 8.192, nello stesso formato di quello ufficiale.

Formato ufficiale (artifacts/tinystories/bpe_*_8192.pickle): vocab = {id: bytes} con 0 = <|endoftext|>, 1 = <|pad|>,
2..257 = i 256 byte, poi un token per ogni fusione; merges = [(bytes, bytes), ...] in ordine di priorità.
Pre-tokenizzazione: la stessa regex di third_party/ncm/tokenization/bpe_tokenizer.py.
Allenamento con la libreria `tokenizers` (byte-level, regex uguale), poi conversione nei pickle.
Campione: una quota di storie di ogni sorgente (default ~2 GB di testo), proporzionale al peso nel mix.
Verifica: su storie mai viste, la codifica della libreria e quella del codice ufficiale devono coincidere.

Uso: RAYON_NUM_THREADS=3 ~/venv/dati/bin/python data/mix/allena_bpe.py [--gb 2] [--verifica 2000]
"""
import argparse
import json
import os
import pickle
import random
import sys
import time

import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.pre_tokenizers import ByteLevel

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTI = os.path.join(ROOT, "data", "mix", "testi")
OUT = os.path.join(ROOT, "data", "mix", "bpe")
REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
SPECIALI = ["<|endoftext|>", "<|pad|>"]

ap = argparse.ArgumentParser()
ap.add_argument("--gb", type=float, default=2.0, help="testo del campione per l'allenamento (GB di caratteri)")
ap.add_argument("--verifica", type=int, default=2000, help="storie di validation per la verifica")
ap.add_argument("--seed", type=int, default=1234)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
stat = json.load(open(os.path.join(TESTI, "statistiche.json")))
fonti = ["tinystories", "simplestories", "cosmopedia"]
car_tot = sum(stat[f"{f}_train"]["caratteri"] for f in fonti)
quota = min(1.0, a.gb * 1e9 / car_tot)
print(f"campione: {quota:.1%} delle storie di ogni sorgente (~{a.gb} GB)", flush=True)


def campione():
    rng = random.Random(a.seed)
    for f in fonti:
        pf = pq.ParquetFile(os.path.join(TESTI, f"{f}_train.parquet"))
        for b in pf.iter_batches(batch_size=20000, columns=["text"]):
            for t in b.column(0).to_pylist():
                if rng.random() < quota:
                    yield t + "<|endoftext|>"


# Byte-level con la stessa regex: prima la divisione in "parole", poi i byte mappati (senza la regex di GPT-2).
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(REGEX), behavior="isolated"),
    ByteLevel(add_prefix_space=False, use_regex=False),
])
tok.decoder = decoders.ByteLevel()
tr = trainers.BpeTrainer(vocab_size=8192, special_tokens=SPECIALI, initial_alphabet=ByteLevel.alphabet(),
                         show_progress=False, min_frequency=2)
t0 = time.time()
tok.train_from_iterator(campione(), trainer=tr)
print(f"allenato in {time.time() - t0:.0f} s, vocabolario {tok.get_vocab_size()}", flush=True)
tok.save(os.path.join(OUT, "tokenizers.json"))

# ---------- conversione nel formato ufficiale ----------
b2u = ByteLevel.alphabet()  # noqa: F841 (solo per chiarezza: la mappa vera è quella di GPT-2 qui sotto)


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


u2b = bytes_to_unicode()


def a_bytes(s):
    return bytes(u2b[c] for c in s)


js = json.loads(tok.to_str())
merges_hf = js["model"]["merges"]
merges_hf = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in merges_hf]
vocab = {0: SPECIALI[0].encode(), 1: SPECIALI[1].encode()}
for b in range(256):
    vocab[2 + b] = bytes([b])
merges = []
for x, y in merges_hf:
    bx, by = a_bytes(x), a_bytes(y)
    merges.append((bx, by))
    vocab[len(vocab)] = bx + by
assert len(vocab) <= 8192, len(vocab)
pickle.dump(vocab, open(os.path.join(OUT, "bpe_vocab_8192.pickle"), "wb"))
pickle.dump(merges, open(os.path.join(OUT, "bpe_merges_8192.pickle"), "wb"))
print(f"pickle scritti: vocabolario {len(vocab)}, fusioni {len(merges)}", flush=True)

# ---------- verifica contro il codice ufficiale ----------
sys.path.insert(0, os.path.join(ROOT, "third_party", "ncm"))
from tokenization.bpe_tokenizer import BPETokenizer  # noqa: E402

uff = BPETokenizer(vocab, merges, {"eos_token": SPECIALI[0], "pad_token": SPECIALI[1]})
rev = {v: k for k, v in vocab.items()}
hf_id_a_nostro = {}
for tok_str, i in json.loads(tok.to_str())["model"]["vocab"].items():
    hf_id_a_nostro[i] = rev[SPECIALI[0].encode()] if tok_str == SPECIALI[0] else (
        rev[SPECIALI[1].encode()] if tok_str == SPECIALI[1] else rev[a_bytes(tok_str)])
ris = {}
rng = random.Random(7)
for f in fonti:
    testi = pq.read_table(os.path.join(TESTI, f"{f}_valid.parquet")).column(0).to_pylist()
    testi = rng.sample(testi, min(a.verifica // 3, len(testi)))
    diversi, ntok, ncar = 0, 0, 0
    for t in testi:
        x = [hf_id_a_nostro[i] for i in tok.encode(t).ids]
        y = uff.encode(t)
        diversi += x != y
        ntok += len(y)
        ncar += len(t)
        assert uff.decode(y) == t, "decodifica non esatta"
    ris[f] = {"storie": len(testi), "codifiche_diverse": diversi, "token_medi": round(ntok / len(testi), 1),
              "caratteri_per_token": round(ncar / ntok, 3)}
    print(f"verifica {f}: {ris[f]}", flush=True)
json.dump({"campione_quota": quota, "verifica": ris}, open(os.path.join(OUT, "verifica.json"), "w"), indent=2)
print("fatto", flush=True)
