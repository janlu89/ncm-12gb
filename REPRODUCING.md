# Reproducing the study

Gianluca Meola · [gianluca.meola89@gmail.com](mailto:gianluca.meola89@gmail.com)

[Research overview](README.md) · [Paper](paper/ncm-12gb.pdf) · [Experiment log](EXPERIMENTS.md)

## Method

- **Metric.** 1,280 stories are generated unconditionally (256 for each of the sampling seeds 42, 0, 1, 2, 3; temperature 1, no top-k or top-p truncation; the level-0 code is drawn from its empirical frequency) and scored by GPT-2 large with the authors' `eval_shard.py` and `eval_merge.py`. The ± values in `results/RUNS.md` are the spread over the five sampling seeds of one model.
- **Decision rules before data.** For each experiment I fixed how to read the result before running it; the rules are in [EXPERIMENTS.md](EXPERIMENTS.md). Exceptions in v0.3, all listed there in sections 25-27: one rule was not followed, one reading was changed after a value was known, and one planned confirmation was not run. The first two cycles used a fixed threshold of 5 points of Gen. PPL (about 3.3% of the baseline); later ones used 6.7% between single runs and 4.7% between means of two seeds, derived from the seed noise measured at 51,200 stories (2.4% per run over 5 seed pairs), always with entropy no more than 0.1 below the reference.
- **Same validation set.** All losses are computed on the first 4,096 validation stories. For runs on the mixed dataset of v0.3 these are the first 4,096 rows of the mixed validation file: story openings of the three sources in turn, also for a generator trained on TinyStories openings only.
- **Pause and resume.** Training writes full checkpoints atomically and can be resumed. A short test compares a resumed run with an uninterrupted one in deterministic mode; the reported runs use the faster non-deterministic mode. Runs cut short by power cuts were either resumed from their last checkpoint (one long run in v0.1, two in v0.2) or repeated, and the interrupted folders are kept in `results/runs/`. In v0.3 the long tokenizer and all three long generators were paused or interrupted and resumed; their history is in EXPERIMENTS.md (sections 26 and 27), and `scripts/controlla_log.py` checks that no logged step is missing. A grown generator resumes in the right state: which repetitions are active follows the trainer's step.
- **Hardware and cost.** RTX 3080 Ti (12 GB), Intel i5-6600K, Windows 10 for the v0.1 runs and Linux for the v0.2 runs, PyTorch 2.14.1 (`torch.compile` for the generator). With the lr 1e-3 recipe on a 12-level tokenizer, a 51,200-story generator run takes 10 to 12 minutes and peaks at 7.0 GiB allocated by PyTorch; 409,600 stories take 62 to 70 minutes. A 38,400-step tokenizer takes about 3 h 15 min. Generators on tokenizers with more levels are slower (about an hour with 40 levels). Looped generators at 409,600 stories take 74 to 84 minutes and peak at 7.0 GiB (16 applied layers) or 8.1 GiB (20). In v0.3 (Linux) the 480,000-step tokenizer takes 39.3 hours and a generator of 5,529,600 texts 13.9 to 15.4 hours.

## Repository layout

| Path | Content |
|---|---|
| `tokenizer/`, `generator/`, `common/` | training code: stage 1 (VQ-VAE), stage 2 (generator), shared loop with pause and resume |
| `configs/` | base configs and every experiment cycle (`configs/cicli/`) |
| `data/` | scripts that pre-compute and verify the official tokenizer's codes; `data/mix/` (v0.3): scripts that build the mixed dataset, and the BPE trained for it |
| `evaluation/` | Gen. PPL with the authors' scripts, code-entropy analysis, reference measurements; v0.3: Gen. PPL of real text, tokenizer floor and per-source losses, sample statistics |
| `benchmarks/` | measurements without training (precision, fragility of codes, speed) |
| `figures/` | the figures above and the scripts that make them |
| `tests/` | tokenizer equivalence with upstream, resume |
| `scripts/` | cycle runner (`ciclo.py`), analysis helpers, detached launchers for Windows (`avvia_detached.ps1`) and Linux (`avvia_detached.sh`, `run_attivi.sh`), WSD descent branch (`discesa.py`) and checkpoint evaluation (`valuta_checkpoint.py`); v0.3: download of the mixed dataset (`scarica_dataset_mix.sh`), log check (`controlla_log.py`) |
| `environment/` | exact package versions (`requirements-data.txt`: the data-preparation environment of v0.3) |
| `third_party/` | how to obtain the upstream code, and its licence |
| `results/` | every run: settings, logs, Gen. PPL, generated samples; `runs_index.csv`; the run-by-run report; v0.3: `evaluation/` (reference and additional measurements) and `data_mix/` (statistics and logs of the mixed dataset) |

Code comments, option names and log fields are in Italian (for example `init_dati` = initialise codebooks from data, `riavvio_fino_al_passo` = restart dead codes up to this step, `sequenze_perfette` = perfectly reconstructed stories). Some comments point to planning documents that are not part of this release.

## Reproducing

Developed on Windows; the v0.2 and v0.3 runs were trained on Linux with the same code. The training and evaluation code is not Windows-specific; the v0.3 data preparation (`data/mix/tokenizza.py`, `scripts/scarica_dataset_mix.sh`) and the guard against a second start of a run need Linux; the `.cmd` and `.ps1` launchers (which assume a virtual environment in `.venv\`) and the `triton-windows` package are. On Linux, `scripts/avvia_detached.sh '<command>' <log> [name]` starts a command as a `systemd-run --user` unit that keeps running after the terminal closes (it puts `$NCM_VENV/bin`, default `~/venv/ncm/bin`, first in `PATH`), and `scripts/run_attivi.sh` lists the running units. Chains are written with `&&`.

1. **Environment.** Python 3.10, then PyTorch 2.14.1 for CUDA 12.6 from the PyTorch index, then `pip install -r environment/requirements.txt` (on Linux replace `triton-windows` with the Triton build that matches PyTorch). The figure scripts additionally need matplotlib and Pillow.
2. **Upstream code** at the pinned commit in `third_party/ncm/`: see `third_party/README.md`.
3. **Authors' files, needed by every run.** `artifacts/tinystories/` with `config.yaml`, the BPE vocabulary and merges, and the official tokenizer and generator checkpoints (repository `hazyresearch/ncm-checkpoints` on Hugging Face, folder `tinystories`). The architecture and the BPE vocabulary are read from there even when training from scratch. **Use the October 2026 release that every result here is based on**, revision `d342ce8aaea58830eef3b8ad473664673e41f692`; the authors replaced these files on 23 November 2026 with a release that was not evaluated here. For example (with `huggingface_hub` 1.0 or later; older versions name the command `huggingface-cli download`) `hf download hazyresearch/ncm-checkpoints --revision d342ce8aaea58830eef3b8ad473664673e41f692 --include "tinystories/*" --local-dir <dir>`, then move the contents of `<dir>/tinystories/` to `artifacts/tinystories/`. SHA-256 of the files used:
   - `tokenizer.pt` (221,861,835 bytes): `76e26003719db32dc3d542518951c286be07d6a5881f29ad5152d299764b0f81`
   - `generator.pt` (356,160,651 bytes): `0acaf4f795390f9f7ccc8f84047867619a1d00e291681e299b855d7e563be6ff`
   - `config.yaml` (2,483 bytes): `4009baccad5a159bfc12cd48f3da17c22c4a281b86f71f2fc70b7c1bbb62004b`
4. **Data.** `data/raw/tinystories/` with `train_bpe_8192.bin`, `train_bpe_8192_offsets.npy` and `valid_bpe_8192.bin` (dataset `hazyresearch/ncm-datasets`, folder `tinystories`; unchanged since 16 October 2026, revision `6580ba41a4b0a976dde876fbe84d25327617b0e6`).
5. **Judge model.** A local copy of GPT-2 large (weights and tokenizer files) in `evaluation/ref_models/gpt2-large/`; the evaluation runs offline.
6. **Only for generators on the official tokenizer:** pre-compute its codes once with `python -I data/build_codes.py` (writes `data/processed/tinystories_codes_official_L128.u16`), then check them with `python -I data/verify_codes.py`.

Tokenizer (the 38,400-step one), a generator on top of it with the settings of the 51,200-story runs, and its evaluation:

```
python -I tokenizer/train_vqvae.py --run auto train.steps=38400 train.micro_batch=256 train.accum=1 train.warmup=1920 train.eval_every=4800 tokenizer.rimedi.init_dati=true tokenizer.rimedi.riavvio_fino_al_passo=1200 export.at_steps=[9600,19200]

python -I generator/train_generator.py --run auto base_config=runs/mytok-12std-dati-rv_9830400_38400x256_s42/export/config.yaml data.codes_file=null train.steps=400 train.accum=8 train.warmup=20 train.eval_every=200 corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4

python -I evaluation/gen_ppl_run.py --run gen-mytok12std-dati-rv-38400x256_51200_400x128_c50_lr1e-3_flex_s42
```

The warm-up is not part of a run's name: always pass it (5% of the steps in almost all reported runs), because the default in `configs/stage2_generator.yaml` is 500 steps. `export.at_steps` writes the two intermediate tokenizer snapshots used above. The exact settings of any run are in `results/runs/<run>/config.yaml`, and the command that started it in `meta.json`.

The looped and grown generators of v0.2 use the same command with `cicli.*` overrides, for example grown 12 → 16 → 20 at 409,600 stories:

```
python -I generator/train_generator.py --run auto train.steps=3200 train.accum=8 train.warmup=160 train.eval_every=1600 train.log_every=10 train.keep_ckpts=1 train.ckpt_every_minutes=5 train.seed=43 data.codes_file=data/processed/tinystories_codes_official_L128.u16 corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4 cicli.prima=4 cicli.blocco=4 cicli.ripetizioni=3 cicli.dopo=4 "cicli.crescita_ai_passi=[1067,2133]"
```

Without `crescita_ai_passi` (or `crescita_al_passo`) the same settings train the looped model from scratch. `evaluation/gen_ppl_run.py` reads the `cicli` section of the run's `config.yaml` to build a generator with the right number of layers.

**Numerics on Linux.** `tests/test_tokenizer.py` switches off cuDNN TF32 (`torch.backends.cudnn.allow_tf32 = False`): with TF32 on, its gradient-accumulation check (T5) failed on Linux (difference 0.33) while passing on Windows, because cuDNN picks different algorithms; without TF32 the difference is 6e-07 and all checks pass. Training keeps PyTorch's default (TF32 on) on both systems, so runs on different systems may differ slightly in their numerics.

**Tools added in v0.2 but not yet used for any reported run:** a warmup-stable-decay schedule (`train.schedule=wsd train.decay_steps=<D>`, cosine stays the default), `generator/train_generator.py --run <name> --estendi <steps>` to extend a WSD run with no decay, `scripts/discesa.py --da <run> --passi <D>` for a descent branch evaluated separately, and `scripts/valuta_checkpoint.py --run <run>` to evaluate a paused run's checkpoint.

A whole experiment cycle runs with `python -I scripts/ciclo.py configs/cicli/<cycle>.yaml`. The cycle runner trains generators only: the tokenizers a cycle refers to must be trained first, and rows that point to a run made by an earlier cycle need that run to exist. `configs/cicli/` also holds a few cycles that were cancelled or never launched; they are kept as part of the record. The verdict line at the bottom of each cycle table applies an automatic 5% single-run rule against the cycle's reference run (and may compare different seeds); it is a screening aid, not the decision rule. Decisions use the rules stated in EXPERIMENTS.md. In the v0.3 cycle tables it also sets runs trained on TinyStories openings against a reference trained on the mix: those "MIGLIORA" lines mean nothing. Weights downloaded from Hugging Face are not finished runs for the cycle runner (their folders have no `log.jsonl`): a cycle that lists one of them trains it again from step 0 and overwrites the downloaded `export/generator.pt`. To score downloaded weights, run `evaluation/gen_ppl_run.py --run <run>` directly, not a cycle.

## v0.3: mixed dataset, tokenizer and three long generators

Everything below was run on Linux (Ubuntu) on the study machine: RTX 3080 Ti (12 GB), Intel i5-6600K (4 cores), 16 GB of RAM. Times are the ones measured in the logs kept in `results/`. Commands are run from the root of the repository; `python` is the training environment of steps 1-6 above, which must be complete first (upstream code, the authors' October 2026 files at revision `d342ce8aaea58830eef3b8ad473664673e41f692`, TinyStories data, GPT-2 large, and the pre-computed codes of the official tokenizer). The whole chain needs about **50 GB of free disk** (13.6 GB of downloads, 7.5 GB of extracted texts, 9 GB of tokenised data plus 8.4 GB of temporary parts, 3.5 GB of official codes, about 2 GB for the tokenizer run and 2.6 GB for each generator run) and about **83 hours of GPU**: 39 for the tokenizer and 44 for the three generators, more in wall-clock time if the machine is shared.

**1. Environment for data preparation** (separate from the training one; Python 3.12):

```
python3.12 -m venv ~/venv/dati && ~/venv/dati/bin/pip install -r environment/requirements-data.txt
```

**2. Download** SimpleStories (8 parquet files, 1.68 GB) and the `stories` subset of Cosmopedia (43 files, 11.90 GB) into `data/raw/`. Needs `curl` and `python3`; it can be run again and resumes partial files.

```
bash scripts/scarica_dataset_mix.sh
```

The script downloads the revisions used in the study: `SimpleStories/SimpleStories` at `e63b8adc3b1a1bdc7cac5b500d150b71346b0628` and `HuggingFaceTB/cosmopedia` at `0ae6ec63f91742bd2d1eaef4f02232c55d719385` (the study itself downloaded the `main` branch, which pointed to these revisions; set `REV_SS` or `REV_CS` in the environment for another revision). TinyStories comes from the files of step 4 above (`data/raw/tinystories/`).

**3. Texts** (about 4 minutes): one clean text per story in `data/mix/testi/` (7.5 GB), with `statistiche.json`. TinyStories is decoded from the authors' files with their BPE (`artifacts/tinystories/bpe_vocab_8192.pickle`).

```
~/venv/dati/bin/python data/mix/prepara_testi.py
```

Expected: 2,717,494 / 2,115,671 / 4,954,049 training stories for TinyStories / SimpleStories / Cosmopedia and 27,630 / 21,371 / 38,915 validation stories (`results/data_mix/testi_statistiche.json`).

**4. BPE** (about 4 minutes): trains the vocabulary of 8,192 tokens on an 11% sample and checks it against the upstream encoder (`third_party/ncm/tokenization/bpe_tokenizer.py`) on 666 validation stories per source. It must print `codifiche_diverse: 0` for the three sources and write `data/mix/bpe/`.

```
RAYON_NUM_THREADS=3 ~/venv/dati/bin/python data/mix/allena_bpe.py
sha256sum data/mix/bpe/bpe_*.pickle data/mix/bpe/tokenizers.json data/mix/base/bpe_*.pickle data/mix/base/tokenizers.json
```

On the study machine a second training gave the same bytes as the files in `data/mix/base/` (hashes in `data/mix/README.md`). If yours differ (another version of `tokenizers`), either continue with your own BPE, copying the two pickles over those in `data/mix/base/` (results will then not match token for token), or use the study's: `mkdir -p data/mix/bpe && cp data/mix/base/bpe_*.pickle data/mix/base/tokenizers.json data/mix/bpe/`. Tokenizers on the mix read the BPE from `data/mix/base/`, next to their base configuration.

**5. Tokenisation and pieces** (about 42 minutes with three threads: 5 for TinyStories, 6 for SimpleStories, 30 for Cosmopedia; peak memory 1.9 GB):

```
RAYON_NUM_THREADS=3 ~/venv/dati/bin/python data/mix/tokenizza.py
```

It writes `data/mix/bpe8192/`: `train_bpe_8192.bin` (8.37 GB), the offsets of the pieces, `train_fonte.npy` (the source of each piece), one validation file per source and `statistiche.json`; it must end with 36,671,644 pieces (5,599,532 + 5,705,214 + 25,366,898). It saves one part per source and, if restarted, skips the finished ones; the `parte_*` files (8.4 GB) can be deleted once it prints `fatto`. What goes wrong otherwise: reading the Cosmopedia parquet file with pyarrow's `iter_batches` keeps the compressed data already read in memory (about 0.11 GB more per 100,000 stories), and the process was killed twice by the system for lack of memory, at 4.1 and 4.2 of 4.95 million stories. The script therefore reads one row group at a time; do not replace that with `iter_batches`, and leave a few GB of RAM free.

**6. Validation file with the sources in turn** (seconds). Without it the 4,096 validation stories used during training would all be TinyStories.

```
~/venv/dati/bin/python data/mix/valida_alternata.py
```

With the study's BPE the result has SHA-256 `f982faa452ff19f868570ae775f22e5900a0f11cc1dc19b3c66ae5736c036d32`.

**7. Tokenizer at the paper's exposure** (480,000 steps × 256; 39.3 hours of training at about 870 pieces per second, 5.5 GiB). `data/mix/base/config.yaml` is the authors' configuration, used for the architecture; the first start initialises the codebooks from data.

```
python -u -I tokenizer/train_vqvae.py --run auto train.steps=480000 train.micro_batch=256 train.accum=1 train.warmup=1920 train.eval_every=24000 train.log_every=200 train.ckpt_every_minutes=5 train.seed=42 tokenizer.rimedi.init_dati=true tokenizer.rimedi.riavvio_fino_al_passo=1200 "export.at_steps=[38400,120000,240000,360000]" base_config=data/mix/base/config.yaml data.dir=data/mix/bpe8192
```

The run is named `mytok-12std-dati-rv-mix_122880000_480000x256_s42`. Expected at the end: 99.97% of tokens and about 96% of stories reconstructed (`export/export.json`). The exported `export/config.yaml` stores the absolute paths of the two BPE files: if you move the clone afterwards, edit those two lines. The first tokenizer on the mix (section 24 of EXPERIMENTS.md, 3.2 hours) is the same command with `train.steps=38400 train.eval_every=4800 train.log_every=50 "export.at_steps=[9600,19200]"`.

**8. Real-text reference and the three generators** (13.9 to 15.4 hours each; 5.8 GiB while training, 7.0 GiB during validation). The first command scores real TinyStories text (about a minute; 8.57 in the study); the cycle then trains and evaluates, in order, the mixed, the bridge and the official generator. The two reference rows at the top of the cycle point to runs of v0.1 (`gen-tokuff_409600_3200x128_c50_lr1e-3_flex_s42` and `_s43`): train them first (the v0.1 command of this recipe with `train.steps=3200`), or delete those two rows and the `rumore:` line from a copy of the cycle file; if they are missing the cycle stops with a message.

```
python -u -I evaluation/genppl_testo_vero.py --dati data/raw/tinystories --bpe artifacts/tinystories
python -u -I scripts/ciclo.py configs/cicli/2026-11-27_v03-generatori-lunghi.yaml
```

To train one of them alone, for example the bridge run (drop `data.solo_fonte=0 data.solo_inizi=true` for the mixed run):

```
python -u -I generator/train_generator.py --run auto train.steps=43200 train.accum=8 train.warmup=2160 train.eval_every=2160 train.log_every=50 train.keep_ckpts=2 train.ckpt_every_minutes=5 train.seed=42 base_config=runs/mytok-12std-dati-rv-mix_122880000_480000x256_s42/export/config.yaml data.dir=data/mix/bpe8192 data.codes_file=null data.solo_fonte=0 data.solo_inizi=true corruption.rate_first=0.5 corruption.rate_last=0.5 model_overrides.use_flex_attention=true model_overrides.flex_block_size=64 train.lr=1.0e-3 train.min_lr=1.0e-4
python -I evaluation/gen_ppl_run.py --run gen-mytok12std-dati-rv-mix-480000x256_5529600_43200x128_c50_lr1e-3_flex_ts-inizi_s42
```

Expected Gen. PPL in the study: 184.54 (mixed), 20.59 (bridge), 18.66 (official); with other hardware, library versions or interruptions expect small differences, and with one seed per run do not read differences of a few percent. Evaluating the three exported generators again from a clean copy of this repository gave the same three values, and `--official` gave 16.58 (30 November 2026).

**9. Additional measurements** (evaluation only):

```
python -u -I evaluation/genppl_testo_vero.py --dati data/mix/bpe8192 --bpe data/mix/bpe
python -u -I evaluation/analisi_v03.py
python -I evaluation/statistiche_campioni.py --run gen-mytok12std-dati-rv-mix-480000x256_5529600_43200x128_c50_lr1e-3_flex_s42 --run gen-mytok12std-dati-rv-mix-480000x256_5529600_43200x128_c50_lr1e-3_flex_ts-inizi_s42 --run gen-tokuff_5529600_43200x128_c50_lr1e-3_flex_s42
python -I scripts/controlla_log.py gen-tokuff_5529600_43200x128_c50_lr1e-3_flex_s42
```

The first scores real pieces of the mix, by source (about 3 minutes); the second measures the tokenizer floor and the validation loss per source of the three generators (about 6 minutes; it expects the three run names above); the third reads the samples left by the evaluation (the published `statistiche_campioni_v03.json` was made with three more `--run` arguments, the two 409,600-story runs of v0.1 on the official tokenizer and the 51,200-piece reference on the mix, and `--out`); the fourth checks the log of a run (add `--runs-dir results/runs` to check the published records). Outputs go to `evaluation/results/`; the study's are in `results/evaluation/`.

**10. Pause, resume, crashes.** A run stops cleanly when a file named `STOP` appears in its folder (`runs/<run>/STOP`): it saves a checkpoint and exits, and the cycle stops with it; `runs/_cicli/STOP` stops a cycle after the current run. To resume, remove the file and run the same command again: a tokenizer or generator restarts from its last checkpoint (one is written every 5 minutes with the settings above), and a cycle skips what is finished. If a training process is killed by a signal (a crash), the cycle runner restarts it from its last checkpoint, up to five times, 30 seconds apart; pauses and ordinary errors are not retried. A second start of a run that is already training exits at once when the run was started by its name, as the cycle runner does; a run started with `--run auto` is not protected, so do not launch the same command twice. Do not stop a training inside a cycle with `kill`: the cycle runner treats it as a crash and restarts it; use the `STOP` file. After any interruption, `scripts/controlla_log.py` tells whether every logged step is present.

**Optional memory cap.** `NCM_GPU_MEM_GB=7.5 NCM_EVAL_BATCH=16` in the environment caps the GPU memory PyTorch may reserve in the training and evaluation processes and lowers the batch of the in-training validation (memory only). The 7.5 GB are the total of the process as `nvidia-smi` shows it: PyTorch gets 0.6 GB less, an estimate of the CUDA context. It was added for a shared GPU, was active for part of the mixed run, and was removed after two crashes whose cause was not established (EXPERIMENTS.md, section 27). It is off unless set; the reported results do not need it.

**Phase-1 short tests** (section 25 of EXPERIMENTS.md). Five tokenizers of 2,400 steps (9 to 16 minutes each, 26 with code corruption), then three cycles of 51,200-piece generators (9 to 19 minutes each); in bash:

```
T="python -u -I tokenizer/train_vqvae.py --run auto train.steps=2400 train.micro_batch=256 train.accum=1 train.warmup=120 train.eval_every=800 train.log_every=50 train.ckpt_every_minutes=5 train.seed=42 tokenizer.rimedi.init_dati=true tokenizer.rimedi.riavvio_fino_al_passo=1200 base_config=data/mix/base/config.yaml data.dir=data/mix/bpe8192"
$T tokenizer.livelli=12 tokenizer.schema=ufficiale
$T tokenizer.livelli=8 tokenizer.schema=lineare
$T tokenizer.livelli=16 tokenizer.schema=lineare
$T tokenizer.livelli=12 tokenizer.schema=ufficiale tokenizer.corruzione_codici.enabled=true
$T tokenizer.livelli=12 tokenizer.schema=ufficiale "data.pesi_fonti=[1,1,1]"
python -u -I scripts/ciclo.py configs/cicli/2026-11-24_mix-f1a.yaml
python -u -I scripts/ciclo.py configs/cicli/2026-11-24_mix-f1b.yaml
python -u -I scripts/ciclo.py configs/cicli/2026-11-24_mix-tok-lungo.yaml
```

The cycles need the 38,400-step tokenizer of step 7 as well. As section 25 explains, these tests are documented as a negative result: at this budget they did not predict the result of the long runs on the mixed dataset.


## Interpretation of budgets and seeds

Stories seen measure data exposure, not distinct examples or equal compute. Training seeds change model initialisation while data order remains fixed. Sampling-seed standard deviations do not measure uncertainty across training runs. Different tokenizers define different code distributions, so raw cross-entropy losses cannot establish equal prediction quality. On the mixed dataset of v0.3 "stories seen" counts pieces of at most 128 tokens, about three quarters of which start mid-story, and a generator trained on the mix is scored on mixed-style text: its Gen. PPL is not comparable with that of a generator trained on TinyStories.

The best 38,400-step tokenizer and the 2,400-step tokenizer used in the generator-budget sweep are separate checkpoints. The prepared 409,600-story generator on our tokenizer requires the latter.
