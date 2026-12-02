# Ciclo 2026-11-24_mix-tok-lungo

Aggiornato: 2026-11-24 21:41. Comuni a tutti i run: `train.steps=400 train.accum=8 train.warmup=20 train.eval_every=200 train.log_every=10 train.keep_ckpts=1`

Rumore tra seed (Gen. PPL, run L12, L12_s43): 56.37

| Run | Differenza dalla base | Val loss | Val L1 | Val L11 | Gen. PPL | ± seed valutazione | Entropia | Δ Gen. PPL vs rif. | seq/s | Minuti |
|---|---|---|---|---|---|---|---|---|---|---|
| L12 | tokenizer 2.400 passi (fase 1A) (`train.seed=42`) | 4.748 | 6.754 | 1.874 | 929.12 | 29.57 | 3.939 | +0.00 | 100 | 12 |
| L12_s43 | tokenizer 2.400 passi, seed 43 (fase 1A) (`train.seed=43`) | 4.784 | 6.753 | 1.905 | 872.75 | 21.06 | 3.911 | -56.37 | 101 | 10 |
| P9600 | copia al passo 9.600 del tokenizer lungo (`train.seed=42 base_config=runs/mytok-12std-dati-rv-mix_9830400_38400x256_s42/export/passo_00009600/config.yaml data.dir=data/mix/bpe8192 data.codes_file=null corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4`) | 5.286 | 6.742 | 2.452 | 960.32 | 42.61 | 3.907 | +31.20 | 101 | 10 |
| P19200 | copia al passo 19.200 del tokenizer lungo (`train.seed=42 base_config=runs/mytok-12std-dati-rv-mix_9830400_38400x256_s42/export/passo_00019200/config.yaml data.dir=data/mix/bpe8192 data.codes_file=null corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4`) | 5.293 | 6.774 | 2.389 | 1071.72 | 34.27 | 3.962 | +142.60 | 101 | 10 |
| L12_38k | tokenizer 38.400 passi (fase 1A) (`train.seed=42`) | 5.265 | 6.578 | 2.308 | 1069.76 | 54.17 | 3.864 | +140.64 | 102 | 10 |
| TS_P9600 | inizi TinyStories, copia al passo 9.600 (`train.seed=42 base_config=runs/mytok-12std-dati-rv-mix_9830400_38400x256_s42/export/passo_00009600/config.yaml data.dir=data/mix/bpe8192 data.codes_file=null corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4 data.solo_fonte=0 data.solo_inizi=true`) | 5.495 | 7.387 | 2.953 | 190.67 | 2.14 | 3.882 | -738.45 | 101 | 10 |
| TS_P19200 | inizi TinyStories, copia al passo 19.200 (`train.seed=42 base_config=runs/mytok-12std-dati-rv-mix_9830400_38400x256_s42/export/passo_00019200/config.yaml data.dir=data/mix/bpe8192 data.codes_file=null corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4 data.solo_fonte=0 data.solo_inizi=true`) | 5.543 | 7.708 | 2.975 | 200.32 | 5.61 | 3.931 | -728.80 | 101 | 10 |

Regola di decisione (docs/piani/ciclo3-operativo.md, 1b): una variante vince solo se la sua Gen. PPL è più bassa di quella del riferimento di oltre il 5% del riferimento, senza abbassare l'entropia di più di 0,1.

- P9600 (+3.4%): nessun miglioramento oltre il 5%
- P19200 (+15.3%): nessun miglioramento oltre il 5%
- L12_38k (+15.1%): nessun miglioramento oltre il 5%
- TS_P9600 (-79.5%): MIGLIORA
- TS_P19200 (-78.4%): MIGLIORA
