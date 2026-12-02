"""Passo 2 del mix (2026-11-23): testi puliti delle tre sorgenti in un formato unico.

Uscita: data/mix/testi/<fonte>_<split>.parquet con una colonna `text` (una storia per riga) e statistiche in
data/mix/testi/statistiche.json.
- TinyStories: decodificato dai file BPE ufficiali (decodifica byte-level esatta); split train/valid originali.
- SimpleStories: colonna `story`; split train/test originali (test -> valid).
- Cosmopedia stories: colonna `text`; validation = 0,8% (2 su 256) scelto in modo deterministico dall'hash del testo.
Pulizia minima: spazi iniziali/finali tolti, testi vuoti scartati, duplicati esatti scartati (per sorgente).
Ambiente: ~/venv/dati (pyarrow). Uso: ~/venv/dati/bin/python data/mix/prepara_testi.py
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()  # solo --help
pa.set_cpu_count(3)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "mix", "testi")
os.makedirs(OUT, exist_ok=True)
stat = {}


def h(t):
    return hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()


class Scrittore:
    """Scrive in streaming (la RAM è 16 GB: Cosmopedia non ci sta tutto in memoria), con deduplicazione esatta."""

    def __init__(self, nome):
        self.nome, self.visti, self.buf = nome, set(), []
        self.n = self.vuoti = self.doppi = self.car = 0
        self.w = pq.ParquetWriter(os.path.join(OUT, f"{nome}.parquet"), pa.schema([("text", pa.string())]),
                                  compression="zstd")

    def add(self, t):
        t = (t or "").strip()
        if not t:
            self.vuoti += 1
            return
        k = h(t)
        if k in self.visti:
            self.doppi += 1
            return
        self.visti.add(k)
        self.buf.append(t)
        self.n += 1
        self.car += len(t)
        if len(self.buf) >= 100000:
            self.flush()

    def flush(self):
        if self.buf:
            self.w.write_table(pa.table({"text": self.buf}))
            self.buf = []

    def close(self):
        self.flush()
        self.w.close()
        stat[self.nome] = {"storie": self.n, "vuoti": self.vuoti, "duplicati": self.doppi, "caratteri": self.car,
                           "caratteri_medi": round(self.car / max(1, self.n), 1)}
        print(f"[{time.strftime('%H:%M:%S')}] {self.nome}: {self.n} storie ({self.doppi} duplicati, {self.vuoti} vuoti)",
              flush=True)


def scrivi(nome, testi):
    w = Scrittore(nome)
    for t in testi:
        w.add(t)
    w.close()


# ---------- TinyStories (dai file BPE ufficiali) ----------
vocab = pickle.load(open(os.path.join(ROOT, "artifacts", "tinystories", "bpe_vocab_8192.pickle"), "rb"))
tab = [vocab[i] for i in range(len(vocab))]


def decodifica(ids):
    return b"".join(tab[i] for i in ids if i > 1).decode("utf-8", errors="replace")


ts = os.path.join(RAW, "tinystories")
stream = np.memmap(os.path.join(ts, "train_bpe_8192.bin"), dtype=np.uint16, mode="r")
off = np.load(os.path.join(ts, "train_bpe_8192_offsets.npy"))
starts = off if off[-1] < len(stream) else off[:-1]
ends = np.append(starts[1:], len(stream))
scrivi("tinystories_train", (decodifica(stream[s:e].tolist()) for s, e in zip(starts, ends)))
v = np.memmap(os.path.join(ts, "valid_bpe_8192.bin"), dtype=np.uint16, mode="r").tolist()
pezzi, cur = [], []
for t in v:
    if t == 0:
        pezzi.append(cur)
        cur = []
    else:
        cur.append(t)
if cur:
    pezzi.append(cur)
scrivi("tinystories_valid", (decodifica(p) for p in pezzi))

# ---------- SimpleStories ----------
ss = os.path.join(RAW, "simplestories")
tr = [pq.read_table(f, columns=["story"]).column(0).to_pylist() for f in sorted(glob.glob(os.path.join(ss, "train-*.parquet")))]
scrivi("simplestories_train", (t for parte in tr for t in parte))
del tr
scrivi("simplestories_valid", pq.read_table(glob.glob(os.path.join(ss, "test-*.parquet"))[0], columns=["story"]).column(0).to_pylist())

# ---------- Cosmopedia stories ----------
cs = sorted(glob.glob(os.path.join(RAW, "cosmopedia_stories", "train-*.parquet")))
assert len(cs) == 43, f"Cosmopedia incompleto: {len(cs)} file su 43"
wt, wv, formati, pubblico = Scrittore("cosmopedia_train"), Scrittore("cosmopedia_valid"), {}, {}
for f in cs:
    t = pq.read_table(f, columns=["text", "format", "audience"]).to_pydict()
    for x, fo, au in zip(t["text"], t["format"], t["audience"]):
        formati[fo] = formati.get(fo, 0) + 1
        pubblico[au] = pubblico.get(au, 0) + 1
        (wv if h((x or "").strip())[0] < 2 else wt).add(x)   # ~0,8% (2/256) in validation
    del t
wt.close()
wv.close()
stat["cosmopedia_formati"] = formati
stat["cosmopedia_pubblico"] = pubblico
json.dump(stat, open(os.path.join(OUT, "statistiche.json"), "w"), indent=2)
print("fatto", flush=True)
