# Ciclo 2026-11-27_v03-generatori-lunghi

Aggiornato: 2026-11-30 17:57. Comuni a tutti i run: `train.steps=43200 train.accum=8 train.warmup=2160 train.eval_every=2160 train.log_every=50 train.keep_ckpts=2 train.ckpt_every_minutes=5`

Rumore tra seed (Gen. PPL, run UFF_409k_s42, UFF_409k_s43): 0.33

| Run | Differenza dalla base | Val loss | Val L1 | Val L11 | Gen. PPL | ± seed valutazione | Entropia | Δ Gen. PPL vs rif. | seq/s | Minuti |
|---|---|---|---|---|---|---|---|---|---|---|
| UFF_409k_s42 | ufficiale, 409.600 storie (v0.1) (`train.seed=42`) | 1.920 | 6.518 | 0.394 | 26.04 | 0.48 | 3.952 | +7.38 | 116 | 256 |
| UFF_409k_s43 | ufficiale, 409.600 storie, seed 43 (v0.1) (`train.seed=43`) | 1.915 | 6.515 | 0.393 | 25.71 | 0.12 | 3.946 | +7.05 | 116 | 63 |
| NOI | tokenizer nostro del mix, generatore sul mix (`train.seed=42 base_config=runs/mytok-12std-dati-rv-mix_122880000_480000x256_s42/export/config.yaml data.dir=data/mix/bpe8192 data.codes_file=null corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4`) | 1.993 | 5.829 | 0.439 | 184.54 | 16.17 | 4.037 | +165.88 | 107 | 1892 |
| PONTE | tokenizer nostro del mix, generatore sugli inizi TinyStories (`train.seed=42 base_config=runs/mytok-12std-dati-rv-mix_122880000_480000x256_s42/export/config.yaml data.dir=data/mix/bpe8192 data.codes_file=null data.solo_fonte=0 data.solo_inizi=true corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4`) | 2.622 | 6.540 | 0.951 | 20.59 | 0.38 | 3.989 | +1.93 | 105 | 1349 |
| LORO | tokenizer ufficiale, generatore su TinyStories (`train.seed=42 data.codes_file=data/processed/tinystories_codes_official_L128.u16 corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4`) | 1.376 | 6.475 | 0.276 | 18.66 | 0.15 | 3.953 | +0.00 | 113 | 1251 |

Regola di decisione (docs/piani/ciclo3-operativo.md, 1b): una variante vince solo se la sua Gen. PPL è più bassa di quella del riferimento di oltre il 5% del riferimento, senza abbassare l'entropia di più di 0,1.

- NOI (+889.0%): nessun miglioramento oltre il 5%
- PONTE (+10.3%): nessun miglioramento oltre il 5%
