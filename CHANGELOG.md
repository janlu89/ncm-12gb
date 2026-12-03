# Changelog

All notable changes to this research note, its results and its code. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), adapted to research: each version lists findings, negative results, code, data and corrections, and says whether earlier conclusions changed. Every number is traceable to `results/runs/` and [EXPERIMENTS.md](EXPERIMENTS.md).

## 0.3 — 2026-12-02

DOI: [10.5281/zenodo.24749412](https://doi.org/10.5281/zenodo.24749412) (all versions: [10.5281/zenodo.24408540](https://doi.org/10.5281/zenodo.24408540)).

### Findings added
- **With a tokenizer trained here at the paper's exposure on mixed data, and generators trained 13.5 times longer, the Gen. PPL ratio to the official tokenizer is 1.10×: reduced, not shown closed** ([README section 5](README.md#5-a-mixed-dataset-a-tokenizer-at-the-papers-exposure-three-long-generators--new-in-v03); PDF section 6; EXPERIMENTS sections 23-27; section numbers below are those of EXPERIMENTS.md). Three standard 12-layer generators, improved recipe, 5,529,600 texts (43,200 steps × 128), seed 42: official tokenizer on TinyStories 18.66; our mixed-data tokenizer with a generator trained on the TinyStories story openings of the mix ("bridge") 20.59; our tokenizer with a generator trained on the whole mix 184.54 (mixed-style text, not comparable with the other two). v0.1 measured 1.39× and 1.62× with TinyStories-only tokenizers at shorter budgets. Rule fixed before the runs: closed at 1.05 or below, reduced below 1.39.
- A mixed dataset: TinyStories + SimpleStories + Cosmopedia stories, 9,787,214 training stories, a new byte-level BPE of 8,192 tokens in the authors' format (identical, token for token, to the upstream encoder on 666 held-out stories per source), 36,671,644 pieces of at most 128 tokens, 26.7% of them story openings.
- A tokenizer trained on it for 480,000 steps × 256 (122.88M pieces, R12 recipe without code corruption): 99.97% of tokens and 96.3% of stories reconstructed on mixed validation openings; 95.8% already at step 120,000; codes in use at levels 0 / 1 / 2: 9% / 16% / 43%.
- The improved generator recipe (lr 1e-3) holds for 43,200 steps: validation loss falls at every evaluation in all three runs. On the official tokenizer it reaches 18.66, 27.9% below the same recipe at 409,600 stories (25.88) and 12.5% above the authors' full released model in this evaluation (16.58); "close" by the rule would have been below 18.24. Whether a lower learning rate would do better at this budget was not tested.
- Reconstruction of real text is not the bottleneck for either tokenizer: real TinyStories openings encoded and decoded score 8.45 (ours) and 8.54 (official), like real text (8.40 and 8.57). How robust each decoder is to the imperfect codes of a generator was not measured.
- Not shown: that the gap is closed, or which change lowered the ratio. One training seed per long run and one tokenizer; the rule named a 5% margin for single-seed differences and 1.103 is 5.0% above 1.05, so 1.10 cannot be told from 1.05. Between the bridge and the official run the tokenizer's training data, the BPE vocabulary and its exposure to TinyStories change together with the tokenizer. No TinyStories-only tokenizer was paired with a 5.53M-text generator, so the effect of the generator budget alone is unknown; counted in TinyStories story openings, the mixed-data tokenizer saw about 9.1M, close to the 9.83M of the 38,400-step tokenizer of v0.1.

### Negative results
- **The generator trained on the mix is weak** (EXPERIMENTS section 27): 184.54, 9.85 times real mixed text (18.73); sample entropy 0.19 below real mixed text, so the entropy guard is not met; 37% of its samples end before position 128. It saw 15% of one pass over the mix.
- **Short tests did not predict the long result on the mixed data** (EXPERIMENTS sections 25-26). With generators of 51,200 pieces (0.14% of the mix), the tokenizer trained for 38,400 steps gave worse text than the one trained for 2,400 (on the mix 929.12 → 1,069.76, same generator seed; on TinyStories openings 141.45 → 204.75, against 106.54 and 91.46 for the TinyStories-only tokenizers of v0.1), yet the 480,000-step tokenizer is at 1.10× with a long generator. No tokenizer was evaluated at both budgets, so whether the short-budget ranking reverses was not tested. The rule written before the snapshot test said the longer-trained tokenizer should be dropped and the cause understood; it was not followed, on a rule-of-thumb argument worked out after the snapshot results (disclosed in EXPERIMENTS section 26).
- In those short tests 8 levels was clearly worst (+48.6%), as in v0.1. Code corruption during tokenizer training (−26.7%) and 16 levels (−20.5%) looked better, balanced sources worse (+16.8%); none of the three was re-tested at a meaningful budget: unconfirmed in either direction. Code corruption halves tokenizer training speed (404 against 853 pieces per second).
- The real-text reference of the paper is not reproduced: 8.57 for real TinyStories text with the script written here, against 9.67 in the paper (unexplained).

### Code and tooling
- Mixed dataset: `scripts/scarica_dataset_mix.sh`, `data/mix/prepara_testi.py`, `data/mix/allena_bpe.py`, `data/mix/tokenizza.py`, `data/mix/valida_alternata.py`; `data/mix/base/` holds the base configuration and the BPE trained for the mix; `environment/requirements-data.txt`.
- `common/data.py`: selection of training pieces (`data.pesi_fonti`, `data.solo_fonte`, `data.solo_inizi`) and `dati_train`, used by tokenizer, generator, codebook initialisation and the level-0 statistics of the export; without options the data order is the same as before.
- `tokenizer/stage1.py`: option `tokenizer.corruzione_codici` (code corruption during tokenizer training; off by default).
- `common/nomi.py`: name suffixes `-mix`, `-corr`, `-bil` for tokenizers and `bil`, `ts` / `ss` / `cosmo`, `inizi` for generators.
- `common/gpu.py`, `evaluation/con_limite.py`: optional cap on the GPU memory of a process (`NCM_GPU_MEM_GB`, `NCM_EVAL_BATCH`), off by default. It was active for part of one run and then removed (see Data and runs).
- `common/trainer.py`, `generator/train_generator.py`, `tokenizer/train_vqvae.py`: a second start of a run that is already training stops at once (Linux only, and only when the run was launched by its name, as `scripts/ciclo.py` does; not with `--run auto`). `scripts/ciclo.py`: a training process killed by a signal is restarted from its last checkpoint, up to five times.
- Evaluation: `evaluation/genppl_testo_vero.py` (Gen. PPL of real text), `evaluation/analisi_v03.py` (tokenizer floor, validation loss per source), `evaluation/statistiche_campioni.py` (sample length, entropy, doubled words), `scripts/controlla_log.py` (checks the log of an interrupted run).
- `results/make_report.py`: a "Data" column in both tables and in `runs_index.csv` (appended as the last column).
- `paper/build_paper.py`: new section, figure and version-history rows.

### Data and runs
- 23 new run folders (7 tokenizers, 16 generators), 4 cycle tables and 7 chain logs in `results/runs/`; `results/RUNS.md` and `runs_index.csv` regenerated (27 tokenizer runs, 108 evaluated generator runs, 5 interrupted or cancelled). New: `results/evaluation/` and `results/data_mix/`.
- Four cycle definitions in `configs/cicli/` (`2026-11-24_mix-f1a`, `-f1b`, `-tok-lungo`, `2026-11-27_v03-generatori-lunghi`).
- Execution history of the three long runs, in full in EXPERIMENTS section 27: the mixed run had one unplanned shutdown, two crashes of the training process (segmentation faults, the second inside the NVIDIA driver library) while a GPU memory cap of 7.5 GB was active, one pause and two accidental second starts that took no step; the cap was removed for its last 4,475 steps and for the other runs. The bridge run was paused once, with one more accidental second start on resuming; the official run was paused once and resumed after the computer froze. The 480,000-step tokenizer was paused five times and interrupted once. All resumed from their last checkpoints; `scripts/controlla_log.py` finds no logged step missing in the final trajectories.
- In one console log a user name inside a temporary path was replaced by `user`.
- Four checkpoints added to Hugging Face ([janlu89/ncm-12gb](https://huggingface.co/janlu89/ncm-12gb)): the mixed-data tokenizer and the three long generators.

### Upstream
- Checked on 30 November 2026: the authors' training code is still not released (issue #10 open); [issue #30](https://github.com/HazyResearch/ncm/issues/30), opened from this study, has no reply; the latest commit of `hazyresearch/ncm-checkpoints` is still the last of the three of 23 November 2026 (`171e156f`), not evaluated here. All v0.3 results use the October 2026 release (revision `d342ce8aaea58830eef3b8ad473664673e41f692`). The upstream code moved on after the commit pinned here; on 29 November 2026 the authors merged pull request #20 ("Initialize EMA cluster sizes to match ema_w"). The quantizer of this study has set those cluster sizes to 1 since v0.1 (`tokenizer/quantizer.py`), so the change does not affect its results.
- Code corruption during tokenizer training is prior work: an option of the authors' LM1B tokenizer configurations (`config/eval/lm1b-small.yaml`, `-medium`, `-large`), implemented in ja-ncm, a training implementation with Japanese models from which the loss weight 0.5 is taken (https://github.com/ronantak/ja-ncm, commits signed by Ronan Takizawa; the address given in upstream issue #10, `ronantakizawa/ja-ncm`, returned 404 on 30 November 2026).

### Corrections
- None to v0.1 or v0.2 results.
- Wording about upstream, in the README, the PDF and EXPERIMENTS section 3 since v0.2: "the authors report 15.40 for the new release". The 15.40 is in the commit message of the first of the three commits of 23 November 2026 (`64de807f`, a 15,000-step EMA generator); the current files (`171e156f`, a 30,000-step EMA generator) come with no score. No result of this study depends on it.
- Deviation from a criterion written beforehand (EXPERIMENTS sections 25 and 27): the real-text check was to invalidate the real-text numbers of the mix if it did not reproduce the paper's 9.67. A first value of 8.40 (24 November) led to keeping them as "indicative"; the check then gave 8.57 and the reading was changed to "the same script on both sides" about eight minutes after the first long run had started, before any long-run result existed.
- Second deviation (EXPERIMENTS sections 25 and 26): the rule that said to drop the longer-trained tokenizer after the short tests, and to understand the cause, was not followed. The medium-budget confirmation planned for code corruption and 16 levels was not run.
- Reconstruction of the official tokenizer: v0.1 reports 93.3% perfect stories counting padded positions; the floor measurement of v0.3 ignores them and gives 97.3% on 1,280 stories. Both are kept; they measure different things.
- `data/mix/prepara_testi.py`: the comment said 0.5% of Cosmopedia goes to validation; the code takes 2 of 256 hash values (0.78%), as the counts show.

### Conclusions
- **Unchanged:** all v0.1 and v0.2 results and conclusions.
- **Qualified:** the 1.39× tokenizer gap of v0.1 stands for the TinyStories tokenizers and short budgets it was measured on. With a tokenizer trained on 12.5 times more pieces, of mixed data, and generators trained 13.5 to 108 times longer, the ratio is 1.10× (one seed per run; several things change at once).
- **Added:** the findings above, stated as "reduced, not shown closed"; short screening tests on the mixed dataset did not predict the long result and are best used only to discard clear losers.

## 0.2 — 2026-11-23

DOI: [10.5281/zenodo.24478988](https://doi.org/10.5281/zenodo.24478988) (all versions: [10.5281/zenodo.24408540](https://doi.org/10.5281/zenodo.24408540)).

### Findings added
- **A looped generator can be grown in depth during training without a measurable loss of quality (no difference beyond the 4.7% two-seed threshold), at equal or lower compute counted as applied layers averaged over steps** ([README section 4](README.md#4-a-looped-generator-can-be-grown-in-depth--new-in-v02); EXPERIMENTS sections 19-22). Generator: 4 layers + a block of 4 layers applied R times with shared weights + 4 layers. Growth: training starts with one repetition; later repetitions switch on at fixed steps as exact copies of the trained block; one cosine learning-rate curve. Official tokenizer, 409,600 stories, means of two seeds: 12 layers standard 25.88; 16 applied layers from scratch 25.10; grown 12 → 16 24.52 (−2.3%, 12.5% fewer applied layers, measured training time 3–13% lower); grown 12 → 16 → 20, ending at 20 applied layers, 24.17 (−3.7%, same average number of applied layers). Both grown models tie with 16 from scratch under the 4.7% rule for two-seed means, fixed before the second-seed runs (after the seed-42 results); none is worse. No 20-layer model was trained from scratch at this budget.
- At 51,200 stories a looped 4 + 2×2 + 4 generator (12 applied layers, 74.4M parameters, −16%) ties with the standard 12-layer generator (64.18 vs 65.89, one seed).
- Not shown: that growth improves quality. The grown model is below the from-scratch model in all four long comparisons, with seeds agreeing within 0.2-0.7; both two-seed comparisons with 16 from scratch are ties, and each single-seed comparison is within the 6.7% single-run threshold. The only comparison beyond the threshold is grown 12 → 16 → 20 against the 12-layer generator (−6.6%), which uses more compute and was added to the rule after seed 42 had shown −5.2%. At 51,200 stories growth varies strongly between seeds (60.91 / 68.25).
- Confounds stated in README section 4: initialisation scaled by the full number of applied layers; 12-layer baselines on Windows 10, looped runs on Linux; shared data order and shared references; thresholds derived at 51,200 stories.

### Negative results
- Dead-code restart threshold relative to each level (EXPERIMENTS section 17): Gen. PPL 114.90 against 106.54 (one seed). A check without training confirms that the fixed threshold (0.1) lies above the uniform per-step share of a level-0 code (0.0625), so restart is expected to replace all but the most used level-0 codes; making it relative does not fill level 0.
- Codebook EMA decay 0.9968, matching the official tokenizer's memory in stories (section 18): 157.80 against 106.54 (one seed).

### Code and tooling
- `generator/stage2.py`: option `cicli` (looped generator with tied weights, separate blocks and key-value caches); `crescita_al_passo` / `crescita_ai_passi` (growth).
- `generator/train_generator.py`: growth state follows the trainer step, also on resume, and is re-applied after training so that a resume at the final step exports the right state; `--estendi` to extend a run. `generator/stage2.py` rejects growth steps beyond `train.steps`; `scripts/discesa.py` requires a source run without decay.
- `common/trainer.py`: optional warmup-stable-decay schedule (`train.schedule=wsd`), off by default. `scripts/discesa.py` (descent branch) and `scripts/valuta_checkpoint.py` (evaluate a paused checkpoint). These tools were checked without GPU training and are **not yet used** in any reported experiment.
- `evaluation/gen_ppl_run.py`: builds looped generators with the right number of layers.
- `tokenizer/quantizer.py`, `tokenizer/stage1.py`: option `riavvio_soglia_relativa` (off by default). `evaluation/soglia_riavvio_per_livello.py`: reads the restart statistics of a checkpoint.
- `common/nomi.py`: name suffixes `cicli…`, `-cresce…`, `wsd`, `rel`, `-dNNNN`.
- Linux: `scripts/avvia_detached.sh` (detached `systemd-run --user` launcher), `scripts/run_attivi.sh`; `common/rundirs.py` creates runs in `runs/` on Linux.
- `tests/test_tokenizer.py` switches off cuDNN TF32, so the accumulation check passes on Linux as on Windows; training keeps the default.
- `paper/build_paper.py`: new section and figure, `PAPER_FONTDIR` for the fonts on other systems.

### Data and runs
- 17 new run folders (15 generators, 2 tokenizers) and 7 cycle tables in `results/runs/`; `results/RUNS.md` and `runs_index.csv` regenerated (20 tokenizer runs, 92 evaluated generator runs, 5 interrupted or cancelled).
- Seven new cycle definitions in `configs/cicli/`.
- Two long runs were interrupted by unplanned shutdowns and resumed from their last checkpoints (grown 12 → 16 seed 42: reached step about 430, resumed from 267, before its switch step; 16 from scratch seed 43: reached about 2,260, resumed from 2,141); the repeated steps were recomputed.
- Six looped generators added to Hugging Face ([janlu89/ncm-12gb](https://huggingface.co/janlu89/ncm-12gb)).

### Upstream checkpoints
- All results in v0.1 and v0.2 use the authors' TinyStories release of 14–16 October 2026 (`hazyresearch/ncm-checkpoints`, revision `d342ce8aaea58830eef3b8ad473664673e41f692`). The authors replaced `tokenizer.pt`, `generator.pt` and `config.yaml` on 23 November 2026 (and report gen-PPL 15.40 for the first replacement in its commit message); the new release was not evaluated here. README, REPRODUCING.md and `third_party/README.md` now pin the revision and give the file hashes.

### Corrections
- None to v0.1 results.
- `evaluation/gen_ppl_run.py --official` failed after the looped-generator change (it read the configuration of a run that does not exist); fixed before release. A regression introduced while preparing v0.2; no published number affected.
- Wording: the paper's training budgets (122.88M and 102.4M stories) are attributed to the paper, not to the released checkpoints; training code is described as not released (upstream issue #10 open on 23 November 2026).

### Conclusions
- **Unchanged:** all v0.1 results and conclusions, including the remaining 1.39× tokenizer gap, which the two new tokenizer tests did not narrow.
- **Added:** the growth finding above, stated as "no measurable loss of quality", not as an improvement.

## 0.1 — 2026-11-20 (UTC), archived on Zenodo 2026-11-21

Initial release ([tag v0.1](https://github.com/janlu89/ncm-12gb/tree/v0.1); DOI [10.5281/zenodo.24408541](https://doi.org/10.5281/zenodo.24408541)); published on 21 November 2026 with weights on Hugging Face.

### Findings
- Initialising codebooks from data (k-means) lowers Gen. PPL from 222.78 to 115.38 (−48.2%; two generator seeds, one tokenizer per configuration). Early-only dead-code restart adds −6.2% (108.17).
- A retuned short-budget generator recipe lowers Gen. PPL from 150.67 to 66.26 on the official tokenizer (−56.0%, two seeds), mostly from raising the learning rate to 1e-3; −41.4% at 102,400 stories.
- Longer tokenizer training (38,400 steps, two tokenizer seeds) gives 92.35: a 1.39× gap to the official tokenizer (66.26) remains.
- With eight times more generator training (409,600 stories) both tokenizers improve, but the ratio stays at 1.62× for the 2,400-step tokenizer.

### Negative results
- Tokenizer batch size, removal of level-0 normalisation and fp64 encoding of the official tokenizer did not eliminate the gap.

### Diagnostics
- Mean code usage ranks our tokenizers better than reconstruction (Spearman −0.90 vs −0.48, post hoc, ten tokenizers).
- Level 0 is nearly inert in the official decoder (0.07% of tokens change when it is swapped) but carries content in ours (4.0-5.5%); a batch-4,096 tokenizer with an inert level 0 still scores 100.36. Candidate, not cause.

### Code, data and runs
- Training code for tokenizer and generator, pause and resume, cycle runner, evaluation with the authors' scripts; 16 experiments; 18 tokenizer runs, 77 evaluated generator runs, 5 interrupted or cancelled; four checkpoints on Hugging Face.
