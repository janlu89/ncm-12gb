"""Dati TinyStories tokenizzati: righe di lunghezza fissa e campionamento riproducibile e riprendibile.

Formato dei file (vedi docs/riferimenti/dati-tinystories.md): token uint16, una storia termina con EOS;
il train ha un file di offset (int64), il validation si separa con EOS.
"""
import os

import numpy as np
import torch

EOS_ID = 0
PAD_ID = 1


def _to_rows(stream, starts, ends, length, pad_id):
    rows = np.full((len(starts), length), pad_id, dtype=np.int64)
    for i, (s, e) in enumerate(zip(starts, ends)):
        seg = stream[s:min(e, s + length)]
        rows[i, :len(seg)] = seg
    return rows


class TrainStories:
    """Campiona storie del train in ordine casuale, un'epoca alla volta, senza ripetizioni.

    L'ordine dipende solo da (seed, epoca): lo stato da salvare è {"epoch", "pos"}.
    Ogni storia viene troncata o completata con PAD fino a `length` token.
    """

    def __init__(self, data_dir, length, seed, pad_id=PAD_ID, prefix="train_bpe_8192",
                 pesi_fonti=None, solo_fonte=None, solo_inizi=False):
        # Selezione (2026-11-24, dataset misto): `train_fonte.npy` dà la sorgente di ogni pezzo.
        #   pesi_fonti=[1,1,1]: in ogni epoca ogni sorgente pesa in proporzione al suo peso (le piccole si ripetono);
        #   solo_fonte=k: solo i pezzi della sorgente k;  solo_inizi=True: solo i pezzi che iniziano una storia.
        # Senza opzioni il comportamento è quello di prima (stessa permutazione).
        self.stream = np.memmap(os.path.join(data_dir, f"{prefix}.bin"), dtype=np.uint16, mode="r")
        off = np.load(os.path.join(data_dir, f"{prefix}_offsets.npy"), allow_pickle=False)
        self.starts = off if off[-1] < len(self.stream) else off[:-1]
        self.ends = np.append(self.starts[1:], len(self.stream))
        self.n = len(self.starts)
        self.length, self.seed, self.pad_id = int(length), int(seed), int(pad_id)
        self.sel, self.gruppi, self.pesi = None, None, None
        if pesi_fonti or solo_fonte is not None or solo_inizi:
            pf = os.path.join(data_dir, "train_fonte.npy")
            assert os.path.exists(pf) or (solo_fonte is None and not pesi_fonti), \
                "pesi_fonti / solo_fonte richiedono train_fonte.npy (dataset misto)"
            fonte = np.load(pf) if os.path.exists(pf) else np.zeros(self.n, dtype=np.uint8)
            assert len(fonte) == self.n, "train_fonte.npy non corrisponde ai pezzi"
            mask = np.ones(self.n, dtype=bool)
            if solo_fonte is not None:
                mask &= fonte == int(solo_fonte)
            if solo_inizi:
                mask &= self._inizi(data_dir, prefix)
            cand = np.flatnonzero(mask)
            if pesi_fonti:
                p = np.asarray([float(x) for x in pesi_fonti])
                self.gruppi = [cand[fonte[cand] == k] for k in range(len(p))]
                assert all(len(g) > 0 for g, w in zip(self.gruppi, p) if w > 0), "sorgente con peso ma senza pezzi"
                self.pesi = p / p.sum()
            else:
                self.sel = cand
            self.n = len(cand)
        self.epoch, self.pos = 0, 0
        self._perm = self._make_perm(self.epoch)

    def _inizi(self, data_dir, prefix):
        """ Pezzi che iniziano una storia (token precedente = EOS), con cache su disco. """
        path = os.path.join(data_dir, f"{prefix}_inizi.npy")
        if os.path.exists(path):
            return np.load(path)
        s = self.starts
        ok = np.zeros(len(s), dtype=bool)
        ok[s == 0] = True
        for a in range(0, len(s), 1 << 22):                  # a blocchi: lettura ordinata dal memmap
            b = s[a:a + (1 << 22)]
            nz = b > 0
            ok[a:a + len(b)][nz] = self.stream[b[nz] - 1] == EOS_ID
        np.save(path, ok)
        return ok

    def _make_perm(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        if getattr(self, "gruppi", None) is not None:
            parti = []
            for g, w in zip(self.gruppi, self.pesi):
                m = int(round(w * self.n))
                if m == 0:
                    continue
                rip = -(-m // len(g))
                parti.append(np.concatenate([g[rng.permutation(len(g))] for _ in range(rip)])[:m])
            tutto = np.concatenate(parti)
            return tutto[rng.permutation(len(tutto))]
        if getattr(self, "sel", None) is not None:
            return self.sel[rng.permutation(self.n)]
        return rng.permutation(self.n)

    def next_batch(self, batch_size):
        out = []
        need = batch_size
        while need > 0:
            take = min(need, len(self._perm) - self.pos)
            out.append(self._perm[self.pos:self.pos + take])
            self.pos += take
            need -= take
            if self.pos == len(self._perm):
                self.epoch += 1
                self.pos = 0
                self._perm = self._make_perm(self.epoch)
        idx = np.concatenate(out)
        rows = _to_rows(self.stream, self.starts[idx], self.ends[idx], self.length, self.pad_id)
        return torch.from_numpy(rows)

    def state_dict(self):
        return {"epoch": self.epoch, "pos": self.pos, "seed": self.seed, "n": self.n, "length": self.length}

    def load_state_dict(self, st):
        assert st["seed"] == self.seed and st["n"] == self.n and st["length"] == self.length, \
            f"stato dati incompatibile: {st} contro seed={self.seed} n={self.n} length={self.length}"
        self.epoch, self.pos = int(st["epoch"]), int(st["pos"])
        self._perm = self._make_perm(self.epoch)


class TrainCodes:
    """Come TrainStories, ma restituisce i codici VQ pre-calcolati (data/build_codes.py) invece dei token.

    Stessa permutazione per (seed, epoca) e stesso stato {"epoch", "pos"}: con lo stesso seed le storie
    arrivano nello stesso ordine di TrainStories.
    """

    def __init__(self, codes_path, seed):
        meta = os.path.splitext(codes_path)[0] + ".json"
        import json
        with open(meta, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.n, self.width = int(self.meta["rows"]), int(self.meta["codes_per_row"])
        self.codes = np.memmap(codes_path, dtype=np.uint16, mode="r", shape=(self.n, self.width))
        self.seed, self.length = int(seed), int(self.meta["length"])
        self.epoch, self.pos = 0, 0
        self._perm = self._make_perm(self.epoch)

    _make_perm = TrainStories._make_perm

    def next_batch(self, batch_size):
        out = []
        need = batch_size
        while need > 0:
            take = min(need, self.n - self.pos)
            out.append(self._perm[self.pos:self.pos + take])
            self.pos += take
            need -= take
            if self.pos == self.n:
                self.epoch += 1
                self.pos = 0
                self._perm = self._make_perm(self.epoch)
        idx = np.sort(np.concatenate(out))           # lettura ordinata dal disco ...
        order = np.argsort(np.argsort(np.concatenate(out)))
        rows = self.codes[idx][order]                # ... poi riportata all'ordine della permutazione
        return torch.from_numpy(rows.astype(np.int64))

    def state_dict(self):
        return {"epoch": self.epoch, "pos": self.pos, "seed": self.seed, "n": self.n, "length": self.length}

    load_state_dict = TrainStories.load_state_dict


def load_valid_rows(data_dir, length, max_stories=None, eos_id=EOS_ID, pad_id=PAD_ID,
                    prefix="valid_bpe_8192"):
    """Le prime `max_stories` storie del validation (separate con EOS), come tensore [N, length]."""
    stream = np.fromfile(os.path.join(data_dir, f"{prefix}.bin"), dtype=np.uint16)
    ends = np.flatnonzero(stream == eos_id) + 1
    starts = np.concatenate([[0], ends[:-1]])
    if max_stories is not None:
        starts, ends = starts[:max_stories], ends[:max_stories]
    return torch.from_numpy(_to_rows(stream, starts, ends, length, pad_id))


def dati_train(config, seed_extra=0):
    """ TrainStories con le opzioni di selezione della sezione `data` della config (2026-11-24). """
    from common import PROJECT_ROOT
    d = config.data
    cartella = d.dir if os.path.isabs(str(d.dir)) else os.path.join(PROJECT_ROOT, str(d.dir))
    pesi = d.get("pesi_fonti", None)
    return TrainStories(cartella, int(d.length), int(d.seed) + int(seed_extra),
                        pesi_fonti=list(pesi) if pesi else None, solo_fonte=d.get("solo_fonte", None),
                        solo_inizi=bool(d.get("solo_inizi", False)))
