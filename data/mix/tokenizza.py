"""Passo 4 del mix (2026-11-23): tokenizzazione con il BPE nuovo e divisione in pezzi da 128 token.

Uscita in data/mix/bpe8192/ (stesso formato di data/raw/tinystories, letto da common/data.py):
- train_bpe_8192.bin (uint16): tutte le storie di train delle tre sorgenti, una dopo l'altra, ognuna chiusa da EOS (0);
- train_bpe_8192_offsets.npy (int64): l'inizio di ogni PEZZO; un pezzo va dal suo inizio al successivo e viene
  troncato a 128 token in lettura. Una storia lunga L dà ceil(L/128) pezzi (il primo è l'inizio della storia, gli altri
  continuazioni); un pezzo finale più corto di --min-coda token viene lasciato attaccato al precedente (e quindi tagliato).
- train_fonte.npy (uint8): sorgente di ogni pezzo (0 tinystories, 1 simplestories, 2 cosmopedia), per bilanciare o filtrare;
- valid_<fonte>_bpe_8192.bin e valid_bpe_8192.bin: storie intere separate da EOS (validation, come TinyStories).
- statistiche.json.
L'ordine delle storie nel file non conta: TrainStories campiona i pezzi in ordine casuale.

Uso: RAYON_NUM_THREADS=3 ~/venv/dati/bin/python data/mix/tokenizza.py
"""
import argparse
from array import array
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTI = os.path.join(ROOT, "data", "mix", "testi")
BPE = os.path.join(ROOT, "data", "mix", "bpe")
OUT = os.path.join(ROOT, "data", "mix", "bpe8192")
FONTI = ["tinystories", "simplestories", "cosmopedia"]

ap = argparse.ArgumentParser()
ap.add_argument("--pezzo", type=int, default=128)
ap.add_argument("--min-coda", type=int, default=16)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)

tok = Tokenizer.from_file(os.path.join(BPE, "tokenizers.json"))
# Mappa id della libreria -> id del formato ufficiale (verificata in allena_bpe.py: codifiche identiche).
import pickle  # noqa: E402
vocab = pickle.load(open(os.path.join(BPE, "bpe_vocab_8192.pickle"), "rb"))
rev = {v: k for k, v in vocab.items()}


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
mappa = np.zeros(tok.get_vocab_size(), dtype=np.uint16)
for s, i in tok.get_vocab().items():
    mappa[i] = rev[s.encode()] if s in ("<|endoftext|>", "<|pad|>") else rev[bytes(u2b[c] for c in s)]
EOS = 0


def codifica(testi):
    enc = tok.encode_batch(testi)
    return [mappa[np.asarray(e.ids, dtype=np.int64)] for e in enc]


stat = {}
t0 = time.time()
import resource  # noqa: E402

LOTTO = 2000   # storie per lotto: con 20.000 storie lunghe (Cosmopedia) il processo arrivava a ~7 GB ed è stato chiuso (OOM, 23/11)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


# ---------- train: una parte per sorgente (riprendibile), poi unione ----------
for k, f in enumerate(FONTI):
    fatto = os.path.join(OUT, f"parte_{f}.json")
    if os.path.exists(fatto):
        stat[f] = json.load(open(fatto))
        print(f"[{time.strftime('%H:%M:%S')}] {f}: già fatta ({stat[f]['storie']} storie, {stat[f]['pezzi']} pezzi)", flush=True)
        continue
    f_bin = open(os.path.join(OUT, f"parte_{f}.bin.tmp"), "wb")
    offsets, pos = array("q"), 0          # inizi dei pezzi, relativi alla parte
    n_storie = n_pezzi = n_tok = n_tok_usati = 0
    # Lettura per gruppi di righe (100.000 storie): `iter_batches` tiene in memoria i dati compressi già letti
    # (misurato 23/11: +0,115 GB ogni 100.000 storie di Cosmopedia, fino all'OOM); così la memoria resta costante.
    pf = pq.ParquetFile(os.path.join(TESTI, f"{f}_train.parquet"), pre_buffer=False)
    for g in range(pf.metadata.num_row_groups):
      testi_g = pf.read_row_group(g, columns=["text"]).column(0).to_pylist()
      pa.default_memory_pool().release_unused()
      for q in range(0, len(testi_g), LOTTO):
        for ids in codifica(testi_g[q:q + LOTTO]):
              arr = np.append(ids, np.uint16(EOS))
              L = len(arr)
              inizi = list(range(0, L, a.pezzo))
              if len(inizi) > 1 and L - inizi[-1] < a.min_coda:
                  inizi.pop()
              for s in inizi:
                  offsets.append(pos + s)
              n_tok_usati += sum(min(a.pezzo, (inizi[j + 1] if j + 1 < len(inizi) else L) - s) for j, s in enumerate(inizi))
              f_bin.write(arr.tobytes())
              pos += L
              n_storie += 1
              n_pezzi += len(inizi)
              n_tok += L
      del testi_g
      if True:
            print(f"[{time.strftime('%H:%M:%S')}] {f}: {n_storie} storie, {n_pezzi} pezzi, {n_tok / 1e6:.0f}M token, "
                  f"memoria max {rss_gb():.1f} GB", flush=True)
    f_bin.flush()
    os.fsync(f_bin.fileno())
    f_bin.close()
    np.save(os.path.join(OUT, f"parte_{f}_offsets.npy"), np.frombuffer(offsets, dtype=np.int64))
    os.replace(os.path.join(OUT, f"parte_{f}.bin.tmp"), os.path.join(OUT, f"parte_{f}.bin"))
    stat[f] = {"storie": n_storie, "pezzi": n_pezzi, "token": n_tok, "token_nei_pezzi": n_tok_usati,
               "token_medi": round(n_tok / max(1, n_storie), 1), "pezzi_per_storia": round(n_pezzi / max(1, n_storie), 2)}
    json.dump(stat[f], open(fatto + ".tmp", "w"), indent=1)
    os.replace(fatto + ".tmp", fatto)       # scritto per ultimo: la parte vale solo se questo file esiste
    print(f"[{time.strftime('%H:%M:%S')}] {f}: finita, {n_storie} storie, {n_pezzi} pezzi", flush=True)
    del offsets

print(f"[{time.strftime('%H:%M:%S')}] unione delle parti", flush=True)
pos, tutti_off, tutte_fonti = 0, [], []
with open(os.path.join(OUT, "train_bpe_8192.bin.tmp"), "wb") as out:
    for k, f in enumerate(FONTI):
        off = np.load(os.path.join(OUT, f"parte_{f}_offsets.npy"))
        tutti_off.append(off + pos)
        tutte_fonti.append(np.full(len(off), k, dtype=np.uint8))
        with open(os.path.join(OUT, f"parte_{f}.bin"), "rb") as src:
            while True:
                buf = src.read(64 << 20)
                if not buf:
                    break
                out.write(buf)
        pos += stat[f]["token"]
        assert out.tell() == 2 * pos, f"dimensione inattesa dopo {f}"
    out.flush()
    os.fsync(out.fileno())
os.replace(os.path.join(OUT, "train_bpe_8192.bin.tmp"), os.path.join(OUT, "train_bpe_8192.bin"))
offsets = np.concatenate(tutti_off)
np.save(os.path.join(OUT, "train_bpe_8192_offsets.npy"), offsets)
np.save(os.path.join(OUT, "train_fonte.npy"), np.concatenate(tutte_fonti))

# ---------- validation (storie intere, separate da EOS) ----------
tutti = []
for f in FONTI:
    testi = pq.read_table(os.path.join(TESTI, f"{f}_valid.parquet")).column(0).to_pylist()
    parti = []
    for q in range(0, len(testi), LOTTO):
        for ids in codifica(testi[q:q + LOTTO]):
            parti.append(np.append(ids, np.uint16(EOS)))
    v = np.concatenate(parti).astype(np.uint16)
    v.tofile(os.path.join(OUT, f"valid_{f}_bpe_8192.bin"))
    tutti.append(v)
    stat[f"{f}_valid"] = {"storie": len(testi), "token": int(len(v))}
np.concatenate(tutti).tofile(os.path.join(OUT, "valid_bpe_8192.bin"))
stat["totale_pezzi"] = len(offsets)
stat["totale_token"] = int(pos)
stat["secondi"] = round(time.time() - t0)
json.dump(stat, open(os.path.join(OUT, "statistiche.json"), "w"), indent=2)
print(json.dumps(stat, indent=1), flush=True)
print("fatto", flush=True)
