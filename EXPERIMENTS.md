# Experiment log

*Training a Next-Concept Model on a single 12 GB GPU* — Gianluca Meola. NCM paper: arXiv 2610.14162.
All experiments of 2026-11-16 to 2026-11-30, in chronological order (sections 1-16: v0.1; sections 17-22: added in v0.2; sections 23-27: added in v0.3). Data: `results/runs/<run>/`, `results/runs_index.csv`, cycle tables in `results/runs/_cicli/`.

## How the experiments were run

- One RTX 3080 Ti (12 GB); TinyStories, 128 BPE tokens per story; generator of 88.6M parameters for the standard 12-level configuration (other level counts change the parameter count). Sections 23-27 (v0.3) also use a mixed dataset of TinyStories, SimpleStories and Cosmopedia stories cut into pieces of at most 128 tokens, with its own BPE; there "stories seen" counts pieces, and Gen. PPL values of generators trained on different data are not comparable with each other.
- Comparisons only at the same number of stories seen (standard: 51,200 = 400 steps × 128), same data order, one variable changed.
- Gen. PPL = generative perplexity with GPT-2 large on 1,280 generated samples = 256 × 5 sampling seeds; "±" is the standard deviation over those 5 seeds. Lower is better.
- Entropy of the generated text is a guard: not more than 0.1 below the reference, otherwise a low Gen. PPL may just be repetitive text.
- Thresholds, from the seed noise measured at 51,200 stories (2.4% per run): 6.7% between single runs, 4.7% between means of two seeds. The first cycles used earlier thresholds, given in their sections.
- "Seed" = model initialisation/training seed (42, 43); the data order is fixed.
- "Official tokenizer" and "official generator" = the authors' TinyStories release of 14-16 October 2026 (`hazyresearch/ncm-checkpoints`, revision `d342ce8aaea58830eef3b8ad473664673e41f692`), in every section. The authors replaced these files on 23 November 2026; the new release was not evaluated.
- The verdict line at the bottom of each cycle table in `results/runs/_cicli/` applies an automatic 5% single-run rule against the cycle's reference run (and may compare different seeds); it is a screening aid, not the decision rule. Decisions use the rules stated in each section below. In the v0.3 tables it also compares runs trained on different data: the "MIGLIORA" lines of `2026-11-24_mix-f1b.md` and `2026-11-24_mix-tok-lungo.md` for the rows trained on TinyStories openings set them against a reference trained on the mix and mean nothing; the one for code corruption was not confirmed at a meaningful budget (section 25).
- Decision rules were written before looking at the data. Exceptions in v0.3: sections 25-27 list a rule that was not followed, a reading changed after a value was known, and a planned confirmation that was not run. Gen. PPL decides; validation loss and reconstruction are reported only, and losses are not comparable across tokenizers.
- All trainings are short: the paper (Tables 5-6) reports training its tokenizer on about 123 million stories and its generator on 102 million (budgets reported in the paper, not stated separately for the released checkpoints); my longest runs saw 9.8 million and 409,600 in v0.1 and v0.2. In v0.3 one tokenizer sees 122.88 million pieces of the mixed dataset and three generators 5.53 million texts.

## Glossary

| Label | Meaning |
|---|---|
| tokuff, tokuff64 | Official tokenizer; the same with codes computed in 64-bit precision |
| mytok | My tokenizer |
| level 0 | The coarsest level, one code per story; at generation time it is sampled from stored frequencies, the generator predicts levels 1-11 |
| `std`, `lin` | Level spacing as in the official tokenizer; linear |
| R1 (`-dati`) | Codebooks initialised from data (k-means) |
| R2 (`-rv`) | Restart of nearly unused codes (usage statistic below 0.1) up to a fixed step: the first 307,200 stories (step 1,200 at batch 256) |
| R12 | Both |
| `-nonorm` | My tokenizer without level-0 normalisation |
| paper recipe (`lin75-25_lr3e-4`) | My reconstruction: linear corruption 0.75→0.25, lr 3e-4 |
| best recipe (`c50_lr1e-3_flex`) | Constant corruption 0.5 + FlexAttention + lr 1e-3 |
| `cNN`, `lin25-75`, `unif0-100`, trailing `l0` | Constant corruption 0.NN; linear increasing; one rate per story; level 0 corrupted too |
| standard generator | 88.6M parameters, 51,200 stories |
| `cicli<a>-<b>x<r>-<c>` | Looped generator (v0.2): a layers, a block of b layers applied r times with shared weights, c layers; e.g. 4 + 4×2 + 4 = 16 applied layers |
| `-cresce<k>`, `-cresce<k2>-<k3>` | Grown looped generator: repetitions after the first switched on at step k, or repetition 2 at k2 and 3 at k3 |
| `-rvrel`, `-d9968` | Tokenizer with dead-code restart threshold relative to each level; with codebook EMA decay 0.9968 |
| applied layers | Transformer layers evaluated per forward pass; a repeated block counts once per repetition. Averaged over the training steps it is used as a compute proxy, not a FLOP count |
| `-pNNNN`, `-ts43` | Generator on a tokenizer snapshot at step NNNN; on a tokenizer trained with seed 43 |
| codes in use | Distinct codes chosen on 4,096 validation stories, out of 4,096 per level (`codici_usati`) |
| mix, piece (v0.3) | The mixed dataset (TinyStories + SimpleStories + Cosmopedia stories, own BPE of 8,192 tokens); a piece is one training row: at most 128 consecutive tokens of a story. 26.7% of the pieces open a story |
| `-mix`, `-corr`, `-bil` | Tokenizer trained on the mix; with code corruption during its training; with the three sources drawn in equal shares |
| `ts-inizi` | Generator trained only on the pieces of the mix that open a TinyStories story (`data.solo_fonte=0 data.solo_inizi=true`) |
| official / bridge / mixed (LORO / PONTE / NOI in the cycle table) | The three long generators of section 27: official tokenizer on TinyStories; our mixed-data tokenizer with a generator on TinyStories openings; our tokenizer with a generator on the whole mix |
| real text | Gen. PPL of real training pieces, measured with `evaluation/genppl_testo_vero.py`: 8.57 for TinyStories (official BPE), against 9.67 reported in the paper |
| live codes | Codes whose usage statistic in the codebook is at least 0.1 |
| perfect stories | Perfectly reconstructed validation stories (`sequenze_perfette`) |
| cycle | Runs compared in one table (`configs/cicli/`); `_interrotta`, `_annullata` = interrupted, cancelled, never used |
| Italian words in file names | `cicli` loops (in run names) or cycles (in folder names), `crescita`/`cresce` growth/grows, `soglia` threshold, `discesa` descent, `ciclo` cycle, `catena` chain of cycles, `conferme` confirmations, `tenuta` hold-up, `coda` tail, `ricetta` recipe, `passi` steps, `rimedi` remedies, `calibrazione` calibration, `livelli` levels, `generatore-lungo` long generator, `norma` normalisation, `ufficiale` official |

**Index:** [1 Reference](#1-reference-measurements-on-the-official-checkpoints) · [2 Resume](#2-pause-and-resume) · [3 First run](#3-first-generator-run-and-gen-ppl-protocol-check) · [4 Cycles 1-2](#4-cycles-1-and-2-input-corruption-and-flexattention) · [5 Cycle 3](#5-cycle-3-budget-low-corruption-rates-learning-rate) · [6 Batch](#6-tokenizer-batch-size-judged-on-reconstruction) · [7 First tokenizer](#7-my-first-tokenizer-against-the-official-one) · [8 Fix](#8-is-my-tokenizer-fix-really-a-fix) · [9 Remedies](#9-remedies-against-code-collapse) · [10 Levels](#10-number-of-levels) · [11 Doubling](#11-tokenizer-training-doubled) · [12 Batch on text](#12-tokenizer-batch-size-judged-on-generated-text) · [13 Test C](#13-test-c-official-tokenizer-with-exact-codes) · [14 Test A](#14-test-a-generator-four-times-longer) · [15 Test B](#15-test-b-two-extremes-on-the-tokenizer) · [16 Fragility](#16-where-are-my-codes-fragile) · [17 Restart threshold](#17-dead-code-restart-threshold-relative-to-each-level) · [18 EMA decay](#18-codebook-ema-decay-matching-the-official-memory) · [19 Looped generator](#19-a-looped-generator) · [20 Growth](#20-growing-the-looped-generator) · [21 Growth confirmation](#21-growth-second-seed-three-stages-409600-stories) · [22 Growth, second seed](#22-growth-at-409600-stories-second-seed) · [Tooling added in v0.2](#tooling-added-in-v02-not-yet-used-in-an-experiment)

---

## 1. Reference measurements on the official checkpoints

*2026-11-16*

- **Question.** How well does the official tokenizer reconstruct, what validation loss does the official generator reach, and is my reconstruction of the generator's input format right?
- **Setup.** No training. `evaluation/reference_official.py`, first 4,096 validation stories, teacher forcing with a one-token EOS prefix, targets = codes of levels 1-11 (640 positions); seed 0, FP32.
- **Decision rule.** None recorded.
- **Results.**

| First k levels | 1 | 4 | 8 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|
| Tokens correct (no padding) | 9.6% | 35.9% | 94.1% | 98.2% | 99.0% | 99.98% |
| Perfect stories | 0 | 0 | 0.4% | 17.7% | 35.0% | 93.3% |

Generator loss per code (nats): official 1.360; input shuffled between stories 16.32; random weights 8.17 (ln 4,096 = 8.32). Official per level: L1 6.64 · L2 5.10 · L6 1.24 · L7 0.47 · L11 0.27. Level 0: 1,632 distinct codes on the validation stories; the frequency table stored in the checkpoint has 2,558 non-zero entries, minimum exactly 1/65,536.

- **Conclusion.** Input format confirmed. The weights show an embedding-only encoder and a one-block decoder, as in the paper. The tokenizer is nearly lossless with 12 levels; coarse levels alone do not reconstruct the text. Unverified: that the level-0 table is a count over 65,536 sequences. A first version of the script computed the partial-level reconstructions wrongly (an in-place accumulation made every partial level equal to the last); the table is from the corrected script, and the generator numbers were never affected.

## 2. Pause and resume

*2026-11-16*

- **Question.** Does a training paused and resumed in a new process give exactly the same numbers as one never interrupted?
- **Setup.** `tests/test_resume.py`: VQ-VAE with fresh weights, 12 steps, micro-batch 16, accumulation 2, BF16, deterministic mode. A1, A2: continuous. B: paused at step 6, resumed in a new process.
- **Decision rule.** None recorded; the comparison is exact equality.
- **Results.**

| Difference | Loss per step | Weights | Buffers | Optimizer | Data state |
|---|---|---|---|---|---|
| A1 vs A2 | 0 | 0 | 0 | 0 | 0 |
| A1 vs B (resumed) | 0 | 0 | 0 | 0 | 0 |

Step-12 loss 8.2682213783 in all three. Stop-file pause on a 400-step run: stopped at step 36, checkpoint (362 MB) written in 1.5 s.

- **Conclusion.** Resume is bit-identical in deterministic mode, and the stop-file pause works. Not tested automatically: pause by keyboard interrupt (same code path). Not measured: without deterministic mode continuous runs may already differ slightly, so bit equality is not expected there.

## 3. First generator run and Gen PPL protocol check

*2026-11-16*

- **Question.** Does my stage-2 script learn? Does my Gen. PPL evaluation reproduce the paper's value on the official checkpoint?
- **Setup.** Run `gen-tokuff_38400_300x128_lin75-25_lr3e-4_s42`: official tokenizer, 300 steps × 128 = 38,400 stories (0.4% of a reduced run I had planned, 10,000 × 1,024 = 10.24M stories; 0.04% of the official generator's budget), lr 3e-4 → 3e-5, warmup 30, level 0 not corrupted. Evaluation `evaluation/gen_ppl_run.py`: sampling seeds 42, 0, 1, 2, 3, temperature 1, no top-k/top-p.
- **Decision rule.** For the official checkpoint: Gen. PPL between 15.0 and 16.6 and entropy between 3.9 and 4.05; outside, stop.
- **Results.** Validation loss 8.17 (random weights) → 6.47 → 5.36 → 4.99 at steps 100, 200, 300 (official model 1.36). At step 300: L1 6.82, L2 7.44, L11 2.51 (official 6.64, 5.10, 0.27).

| Model | Gen. PPL | ± | Entropy |
|---|---|---|---|
| Official, my measurement | 16.58 | 0.47 | 3.969 |
| Official, as reported in the paper | 15.41 | — | 3.98 |
| 300-step run | 214.07 | 5.24 | 3.890 |

- **Conclusion.** The script learns; fine levels learn much faster than coarse ones (L1, L2 almost flat). The acceptance test passed at its upper edge. The +1.2 from the paper is unexplained (unverified guesses: library version, sampling differences); all later comparisons refer to my 16.58. (Added in v0.2: the authors replaced this checkpoint on 23 November 2026 and report 15.40 for the new release in their commit message; not remeasured here. Corrected in v0.3: the 15.40 belongs to the first of three commits of that day, `64de807f`; the current files, `171e156f`, come with no score.) Sampling-seed noise is about 3% of the value. Nothing can be extrapolated from 300 steps (the learning rate had already reached its minimum). Unverified: with an unweighted per-code loss level 1 is 8/640 of the loss, so coarse levels get little signal.

## 4. Cycles 1 and 2: input corruption and FlexAttention

*2026-11-16 to 2026-11-17*

- **Question.** All else equal, which input-corruption scheme gives the best text, and is FlexAttention usable? Do the gains repeat with a second seed and add up?
- **Setup.** `configs/cicli/2026-11-16_ciclo-corruzione.yaml` (6 runs), then `2026-11-17_ciclo2-corruzione.yaml` (6 more). Official tokenizer, 51,200 stories (0.05% of the official generator's budget), lr 3e-4 → 3e-5, warmup 20.
- **Decision rule.** A variant wins only if it improves the base by more than twice the noise without lowering entropy by more than 0.1. Noise from the first seed pair: 2.50, so 5 points.
- **Results.**

| Variant | Seed | Gen. PPL | Entropy | Val loss |
|---|---|---|---|---|
| constant 0.35 | 42 | 131.31 | 3.923 | 3.886 |
| constant 0.5 + Flex | 42 | 131.48 | 3.888 | 4.383 |
| constant 0.5 | 42 / 43 | 134.72 / 140.92 | 3.871 / 3.895 | 4.402 / 4.417 |
| Flex | 42 / 43 | 142.64 / 143.01 | 3.899 / 3.892 | 4.397 / 4.413 |
| linear reversed 0.25→0.75 | 42 | 144.71 | 3.889 | 4.422 |
| base: linear 0.75→0.25 | 42 / 43 | 149.42 / 151.92 | 3.897 / 3.913 | 4.444 / 4.445 |
| level 0 corrupted too | 42 | 150.65 | 3.906 | 4.563 |
| one rate per story, U(0, 1) | 42 | 169.47 | 3.904 | 4.189 |
| constant 0.65 | 42 | 170.56 | 3.850 | 5.139 |

Paired difference from the base: constant 0.5 −12.9 (mean of 2 seeds), Flex −7.8 (2 seeds). Flex: 113 vs 85 seq/s, peak 7.03 vs 5.83 GB. Seed noise from 3 pairs: 2.73 points per run, so 7.7 points for two single runs at 2 sigma. Correlation with Gen. PPL over the 12 runs: final training loss +0.82, validation loss +0.54.

- **Conclusion.** At 51,200 stories: constant 0.5 beats the linear schedule on two seeds; FlexAttention gives +33% speed with a probable, weaker quality gain. High rates hurt. Constant 0.35 and 0.5 are not distinguishable (3.4 points at the same seed); I had first written that 0.35 "is the best", which is not shown, and the 5-point threshold was too low. The two gains add partly (−21.5 expected, −17.9 observed, within noise). A slope helps in neither direction. The per-story rate has the second-best validation loss (4.189; only constant 0.35 is lower, 3.886) and nearly the worst text: validation loss on codes does not predict text quality. Corrupting level 0 has no effect on the text (+0.8%). Level-1 loss is the same in every run (6.77-6.79) except the one with level 0 corrupted (7.06), and already near the official 6.64. Limits: hold-up with more training not verified here (the constant-rate advantage could be an early-steps effect); Flex has no attention dropout, and short runs favour less regularisation; most variants have one seed; the training-loss correlation comes from runs where almost only the corruption varies.

## 5. Cycle 3: budget, low corruption rates, learning rate

*2026-11-17*

- **Question.** Do the two advantages hold at 200 and 800 steps? Where is the minimum between rates 0 and 0.35? What does the learning rate do?
- **Setup.** `configs/cicli/2026-11-17_c3a-tenuta800.yaml`, `_c3b-tenuta200`, `_c3c-coda-corruzione`, `_c3d-learning-rate`, `_c3e-conferme`: 17 runs, official tokenizer, 25,600 / 51,200 / 102,400 stories, warmup 5%. Learning-rate sweep on constant 0.5 + Flex, minimum lr = peak / 10. Two follow-up cycles were stopped early: `_c4a-ricetta800` after two runs (its 102,400 stories are not comparable with the 51,200 standard) and `_c4c-800passi-51k` (800 steps × 64) after one.
- **Decision rule.** Thresholds 5% (single runs) and 3.5% (two-seed means), recomputed per budget from the seed pairs before reading. E = (variant − base) / base at the same seed; at 800 steps E ≤ −threshold = holds, −threshold < E < 0 = undecided, E ≥ 0 = vanished. FlexAttention is adopted for speed if quality is not worse beyond the threshold. Corruption: rates within the threshold of the minimum are equivalent, take the centre; a rate lowering entropy by more than 0.1 is excluded. Learning rate: compare with 3e-4 at 5%; if 1e-3 is best, refine at 6e-4 and 1.5e-3 with two seeds; a winner must pass the hold-up test before adoption.
- **Results.** Recomputed noise per run: 0.7% (200 steps, 1 pair), 2.4% (400, 5 pairs), 2.1% (800, 2 pairs); thresholds 6.7% / 4.7% at 400 and 5.9% / 4.2% at 800.

| Gen. PPL, seed 42 / 43 | 200 steps | 400 steps | 800 steps |
|---|---|---|---|
| base linear 0.75→0.25 | 353.78 / 350.15 | 149.42 / 151.92 | 73.52 / 76.11 |
| constant 0.5 | 318.07 / — | 134.72 / 140.92 | 70.02 / 71.67 |
| FlexAttention | 343.81 / — | 142.64 / 143.01 | 74.51 / — |
| E, constant 0.5 | −10.1% | −8.5% | −5.3% |
| E, FlexAttention | −2.8% | −5.2% | +1.3% |

E is from one seed at 200 steps and two at 400; at 800 steps, two seeds for constant 0.5 and one for FlexAttention. Constant rate at 400 steps: 0 → 224.80; 0.10 → 173.86; 0.20 → 144.61; 0.35 → 131.31 / 138.28; 0.50 → 134.72 / 140.92; 0.65 → 170.56. Learning rate at 400 steps: 1e-4 → 358.09 (+172%); 3e-4 → 131.48 / 134.74; 1e-3 → 65.89 (−49.9%); 3e-3 → 76.87 (−41.5%). Follow-ups: best recipe at 102,400 stories 43.35 / 44.33; paper recipe at 800 × 64 83.16 ± 2.60 (149.42 at 400 × 128, same stories and seed).

- **Conclusion.** Constant 0.5 holds at 800 steps, shrinking with budget (−10.1% → −8.5% → −5.3%). FlexAttention is quality-neutral and was adopted for speed, with the reserve on attention dropout. Rates 0.35-0.50 are equivalent (2.2% apart on two-seed means); the centre (about 0.4) was never run and I kept 0.5. Learning rate 1e-3 halves Gen. PPL at 400 steps (one seed here; seed 43 in section 7: 66.62). The refinement required by the rule was not run, and the lr 3e-4 counterpart at 800 steps was cancelled, so the hold-up of 1e-3 is known only against the paper recipe: −56% at 51,200 stories, −41% at 102,400 (two seeds). Short runs favour high learning rates, and a 4× budget range guarantees nothing at the paper's budget, about 1,000× larger. The single 800 × 64 run was not followed up: no conclusion. Some runs were up to 8% slower than usual (cause not found). Nothing here is comparable with the official model (16.58).

## 6. Tokenizer batch size judged on reconstruction

*2026-11-17*

- **Question.** At equal stories seen (614,400), which batch gives the best tokenizer in a short training: 4,096 (as in the paper), 1,024 or 256?
- **Setup.** Runs `mytok-12std_614400_150x4096_s42`, `_600x1024_s42`, `_2400x256_s42`: 12 levels, 4,096 codes per level, level 0 normalised, usage statistics initialised at 1, no code restart, nested dropout 0.5, lr 5e-4 → 5e-5, seed 42, same data order. No generator trained.
- **Decision rule.** None recorded for the batch choice. Entry criterion for a usable tokenizer: at least 99.9% of tokens reconstructed (no padding), stable encoding, bounded codebook norms.
- **Results.**

| | 4,096 × 150 | 1,024 × 600 | 256 × 2,400 | Official |
|---|---|---|---|---|
| Tokens correct (no padding) | 76.05% | 96.77% | 99.27% | 99.98% |
| Perfect stories | 0.0% | 10.9% | 59.6% | 93.3% |
| Codes in use, mean over levels | 6.7% | 29.2% | 37.0% | — |
| Codes in use at level 0 | 0.17% | 0.61% | 0.34% (14) | — |
| Largest codebook norm | 22.3 | 19.6 | 19.8 | ~1.2 × 10¹¹ |
| Codes changing between encoding batch 256 and 16 | 0.024% | 0.033% | 0.017% | 8.6% |

- **Conclusion.** In the same 12 minutes and on the same stories, more updates with a small batch reconstruct far better. Norms are bounded and encoding is stable. Batch 256 is near the official tokenizer on tokens but far on perfect stories and on middle levels (first 8 levels: 73% vs 94%); the entry criterion was not met. Level 0 is almost unused. I chose batch 256, looking only at reconstruction: section 12 repeats the choice on generated text. Open at this point: whether my normalisation causes the level-0 collapse (section 8: not at 600 steps; section 15: without it level 0 uses more codes, but the text is worse).

## 7. My first tokenizer against the official one

*2026-11-17*

- **Question.** With the same generator, recipe, stories and seed, is the text on my tokenizer better or worse than on the official one?
- **Setup.** `configs/cicli/2026-11-17_t1-mytok-vs-tokuff.yaml`; `mytok-12std_614400_2400x256_s42` (about 200 times fewer stories than the official one); standard generator, both recipes, seeds 42 and 43.
- **Decision rule.** None specific; standard thresholds.
- **Results.**

| Recipe | Seed | Official | Mine | Difference |
|---|---|---|---|---|
| Paper | 42 | 149.42 | 474.54 | +218% |
| Paper | 43 | 151.92 | 463.36 | +205% |
| Best | 42 | 65.89 | 219.24 | +233% |
| Best | 43 | 66.62 | 226.31 | +240% |

Entropy: mine 3.833-3.869, official 3.897-3.939 (within the guard). Best against paper recipe: −52% on mine (two-seed means), −56% on the official one.

- **Conclusion.** My 12-minute tokenizer gives text about 3 times worse, with both recipes and seeds; the recipe gain transfers. Unverified: that the disadvantage sits in the middle and fine levels.

## 8. Is my tokenizer fix really a fix

*2026-11-18*

- **Question.** Is the official tokenizer's encoding instability what I thought, do my two changes (level-0 normalisation, usage statistics initialised at 1) prevent it, and do they cause the nearly empty level 0?
- **Setup.** No runs; scripts and raw results in `benchmarks/2026-11-18/`. Without training: official tokenizer and `mytok-12std_614400_2400x256_s42`, 1,024 validation stories. With training: 600 steps × 256, seed 42, same data. V0 = as the original, V1 = normalisation only, V2 = statistics at 1 only, V3 = both.
- **Decision rule.** Written for a planned 2,400-step comparison: if the level-0 norm grows without stopping in V0 and not in V1/V3, the normalisation is justified; if level 0 is empty only with normalisation, try a lighter one. The check ran at 600 steps; the longer V0 run was not done.
- **Results.**

| | Official | Mine |
|---|---|---|
| Codes changing between batch 256 and 16, 32-bit | 8.58% | 0.017% |
| Same, 64-bit | 0% | 0% |
| 32-bit codes different from the exact 64-bit ones | 13.6% | 0.02% |

Rescaling level 0 equivalently (input norm 1.2e11 → 19.6) leaves the instability (8.7%). Along the level-0 upsampling path the official values fall from about 1e9 to 4,150 and are cancelled down to 5.5, with an absolute 32-bit error of 0.75; in mine they stay between 8 and 14, error 0.003.

| After 600 steps | Tokens reconstructed | Level-0 input norm, step 100 → 600 | Distinct codes level 0 / 1 | Unstable codes |
|---|---|---|---|---|
| V0 | 90.9% | 36 → 21 | 3 / 99 | 0.04% |
| V1 | 92.4% | 19.6 fixed | 2 / 177 | 0.05% |
| V2 | 92.1% | 29 → 15 | 4 / 91 | 0.04% |
| V3 | 93.1% | 19.6 fixed | 8 / 164 | 0.04% |

In all four, level 0 uses a single code at step 100 and level 1 one or two. On 4,096 validation stories: official 1,632 / 3,063 distinct codes at levels 0 / 1, my 2,400-step tokenizer 14 / 427.

- **Conclusion.** The official defect is real: 32-bit precision loss on an ill-conditioned level-0 path, not a logic error. My tokenizers do not have it. It is **not** shown that my changes prevent it: in a short training the unmodified variant is healthy too, and the problem may appear only in long trainings. The normalisation is a protection by construction, not a demonstrated fix. I had named the 1e11 norm as the cause; it is the symptom. The real problem of my tokenizer is code collapse at the coarsest levels, with or without the changes. Effect of the defect on text: section 13.

## 9. Remedies against code collapse

*2026-11-18*

- **Question.** Do codebooks initialised from data (R1) and an early restart of unused codes (R2) improve the generated text?
- **Setup.** Quick test: 600 steps, on top of V3 (`benchmarks/2026-11-18/`). Full test, `configs/cicli/2026-11-18_f1d-rimedi.yaml`: `mytok-12std_614400_2400x256_s42` (random init), `mytok-12std-dati_…` (R1: k-means per level on 8,192 stories), `mytok-12std-dati-rv_…` (R12: also restart of codes with usage statistic below 0.1, up to step 1,200); standard generator, both recipes, generator seeds 42 and 43.
- **Decision rule.** Carry forward the variant best in Gen. PPL beyond the threshold (6.7% single runs, 4.7% two-seed means); if tied, the more stable one.
- **Results.** Quick test, distinct level-0 codes after 600 steps: V3 8, R1 10, R2 70, R12 55; tokens reconstructed 93.1%, 95.1%, 94.1%, 95.0%.

| Tokenizer | Paper recipe, s42 / s43 / mean | Best recipe, s42 / s43 / mean | Ratio to official |
|---|---|---|---|
| Random init | 474.54 / 463.36 / 468.95 | 219.24 / 226.31 / 222.78 | 3.11× / 3.36× |
| R1 | 241.51 / 232.26 / 236.88 | 116.97 / 113.78 / 115.38 | 1.57× / 1.74× |
| R12 | 225.86 / 213.34 / 219.60 | 106.54 / 109.80 / 108.17 | 1.46× / 1.63× |
| Official | 149.42 / 151.92 / 150.67 | 65.89 / 66.62 / 66.26 | 1× |

| Tokenizer | Tokens / perfect stories | Codes in use, mean / level 0 | Code entropy (nats) | Learned by the generator, paper / best |
|---|---|---|---|---|
| Random init | 99.27% / 59.6% | 37.0% / 14 | 6.07 | 12% / 24% |
| R1 | 99.03% / 51.8% | 49.0% / 17 | 7.17 | 32% / 46% |
| R12 | 98.57% / 39.9% | 49.4% / 22 | 7.23 | 33% / 46% |
| Official | 99.62% / 93.3% | — / 1,632 | 7.48 | 41% / 56% |

"Learned" = what the generator learns beyond code frequencies (`evaluation/entropia_codici.py`).

- **Conclusion.** R1 halves Gen. PPL: −49.5% (paper) and −48.2% (best) on two-seed means. R12 against R1: −7.3% and −6.2%, same sign in all four paired comparisons, above the 4.7% threshold. Reconstruction got worse while the text improved: reconstruction does not rank tokenizers. The gain comes from the middle and fine levels (levels 4-10: from about 1,300-1,700 to 1,850-3,000 codes in use; level 7: from 2,855 to 3,241-3,312), not from level 0. No remedy prevents the initial collapse (R1 starts from 456 distinct level-0 codes and has one left at step 100). Instability stays at 0.02%. I carried R12 forward. Limit: only the generator seed was varied; each tokenizer was trained once. For R1 this is unlikely to matter; for the restart (−6/−7%) it could, so "the restart helps" needs a second tokenizer seed. Unverified: the nearly empty levels 0-3 as a cause of the remaining 1.5-1.6× gap.

Early-only dead-code restarts were also proposed in [upstream PR #27](https://github.com/HazyResearch/ncm/pull/27); [issue #16](https://github.com/HazyResearch/ncm/issues/16) discusses restart behaviour and reconstruction versus generation. The contribution here is the measured downstream effect at the tested budgets.

## 10. Number of levels

*2026-11-17 to 2026-11-18*

- **Question.** With the same tokenizer and generator training, which number of levels gives the best text?
- **Setup.** Tokenizers: 614,400 stories, 2,400 × 256, seed 42; 12 levels with official spacing, the others linear. Standard generator, seed 42, both recipes (micro-batch reduced above 12 levels; control at 12 levels: 470.38 vs 474.54). (a) Random-init codebooks: `configs/cicli/2026-11-17_t3-livelli-12-26-40.yaml`, `2026-11-18_t4-livelli-8.yaml`, `2026-11-18_t5-livelli-16.yaml`. (b) R12, after section 9: `2026-11-18_f1e-livelli-rimedi.yaml`.
- **Decision rule.** (a) With more levels a tokenizer is less mature at equal training, so a win of 26/40 would be a strong signal and a loss is not conclusive; threshold 6.7%. (b) For 26 levels, best recipe: the help of the remedies is "progressive" if the gain exceeds the 66% of 16 levels (Gen. PPL below about 153).
- **Results.**

| Levels | Codes per story | (a) tokens / perfect stories / codes in use | (a) Gen. PPL paper / best | (b) Gen. PPL paper / best | (b) entropy paper / best |
|---|---|---|---|---|---|
| 8 | 516 | 99.27% / 59.8% / 44.8% | 647.82 / 281.73 | 335.06 / 170.65 | 3.914 / 3.937 |
| 12 | 641 | 99.27% / 59.6% / 37.0% | 474.54 / 219.24 | 225.86 / 106.54 | 3.859 / 3.873 |
| 16 | 1,032 | 99.43% / 67.1% / 33.0% | 644.75 / 342.72 | 307.24 / 115.54 | 3.777 / 3.841 |
| 26 | 1,677 | 99.55% / 71.9% / 25.9% | 794.77 / 448.91 | 418.63 / 144.73 | 3.710 / 3.780 |
| 40 | 2,580 | 99.63% / 75.4% / 20.9% | 1,401.24 / 896.88 | — | — |

Gain from the remedies (paper / best): −48% / −39%, −52% / −51%, −52% / −66%, −47% / −68% at 8, 12, 16, 26 levels. 12 levels with R12, seed 43: 213.34 / 109.80. Level 0 stays nearly empty with R12 (30, 22, 20 codes at 8, 12, 16 levels).

- **Conclusion.** (a) With random init 12 is best and the text worsens steadily above it while reconstruction improves; this was dominated by code collapse, and the 26- and 40-level results are not valid for judging those level counts. (b) With R12 the order changes: under the best recipe 16 is close to 12 (+5-8% against its two seeds, around the threshold) and 8 is clearly last (+60%); under the paper recipe 12 is clearly ahead. I had first written "12 wins with both recipes", which is not shown for the best recipe. The gain from the remedies grows up to 16 levels, then flattens (rule met narrowly). Entropy falls with the number of levels: 26 levels with the paper recipe is 0.15 below 12, beyond the guard, so its Gen. PPL is optimistic. The generator is 1.6 times slower at 16 levels and 2.5 times at 26. I kept 12 at this budget. Limits: one seed for 8, 16, 26, 40; level count and spacing change together; the order may change with longer training (in the paper's ablation, as reported there, more levels do better).

## 11. Tokenizer training doubled

*2026-11-18 to 2026-11-19*

- **Question.** How much training does my R12 tokenizer need before the text stops improving, and how close does it get to the official one?
- **Setup.** `configs/cicli/2026-11-18_f2-calibrazione.yaml`: `mytok-12std-dati-rv_614400_2400x256_s42` and `mytok-12std-dati-rv_1228800_4800x256_s42`, each trained from scratch; best recipe, seed 42, generator at 51,200 and then 102,400 stories. One 102,400-story run was interrupted at step 490 without a checkpoint and re-run from scratch.
- **Decision rule.** Keep doubling while the gain exceeds 6.7%. When it flattens, compare the last two with the generator at 102,400 stories: the longer tokenizer pulls ahead if it is lower by more than 6.7%.
- **Results.**

| Tokenizer | Tokens / perfect stories | Codes in use, mean / level 0 | Gen. PPL at 51,200 (entropy) | Gen. PPL at 102,400 (entropy) |
|---|---|---|---|---|
| Mine, 2,400 steps | 98.57% / 39.9% | 49.4% / 22 | 106.54 (3.873); seed 43: 109.80 | 65.68 (3.918) |
| Mine, 4,800 steps | 99.27% / 59.9% | 56.5% / 91 | 103.61 (3.910) | 67.59 (3.939) |
| Official | 99.62% / 93.3% | — / 1,632 | 65.89 / 66.62 (3.939) | 43.35 / 44.33 (3.951 / 3.954) |

- **Conclusion.** Doubling gives −2.8% (−4.2% against the two-seed mean), below the threshold, and +2.9% with the longer generator: the rule is not met and the doubling stopped. The tokenizer's own numbers improve a lot and the text entropy rises, which Gen. PPL does not show. Distance from the official tokenizer: 1.6× at 51,200 stories, 1.5× at 102,400. One tokenizer seed. One doubling says little about much longer training: section 15 goes to 38,400 steps and finds a gain.

## 12. Tokenizer batch size judged on generated text

*2026-11-19*

- **Question.** Does the gap depend on the tokenizer batch (mine 256, official 4,096)? Do the coarse levels fill up with a larger batch?
- **Setup.** `configs/cicli/2026-11-19_f2b-batch.yaml`: R12 tokenizers at the same 1,228,800 stories, 256 × 4,800 (section 11), `mytok-12std-dati-rv_1228800_1200x1024_s42`, `mytok-12std-dati-rv_1228800_300x4096_s42`; restart on the first 307,200 stories, seed 42. Standard generator, best recipe, seed 42.
- **Decision rule.** A batch wins if it is below 103.61 by more than 6.7% (below about 96.7).
- **Results.**

| Batch × steps | Tokens / perfect stories | Gen. PPL | Entropy | Live codes at levels 0 / 1 / 2 / 3 | at levels 8 / 9 / 10 |
|---|---|---|---|---|---|
| 256 × 4,800 | 99.27% / 59.9% | 103.61 | 3.910 | 86 / 339 / 868 / 1,336 | 2,820 / 2,919 / 2,874 |
| 1,024 × 1,200 | 98.18% / 30.9% | 98.29 (−5.1%) | 3.909 | 49 / 286 / 737 / 1,341 | 3,314 / 3,539 / 3,542 |
| 4,096 × 300 | 93.86% / 1.2% | 100.36 (−3.1%) | 3.863 | 81 / 303 / 342 / 1,379 | 3,303 / 3,478 / 3,413 |
| Official (4,096 × 30,000) | 99.62% / 93.3% | 65.89 | 3.939 | 2,377 / 3,101 / 3,947 / 4,055 | 4,074 / 4,069 / 4,085 |

- **Conclusion.** No batch passes the threshold: the three give equivalent text. "Coarse levels are empty because of batch 256" is refuted: with batch 4,096 levels 0-2 stay nearly empty while the fine levels fill up. Reconstruction again does not rank tokenizers (1.2% against 59.9% perfect stories, same text). Batch 4,096 lowers the entropy. The choice of 256 was neither wrong nor justified by the text. One seed. Left by exclusion: the 100× longer training of the official tokenizer, the nearly empty coarse levels, the official precision defect (section 13).

## 13. Test C: official tokenizer with exact codes

*2026-11-19*

- **Question.** The official tokenizer computes 13.3-13.6% of its codes differently from the exact ones. Does that help or hurt generation, and is it part of its advantage over mine?
- **Setup.** `configs/cicli/2026-11-19_c-ufficiale-64bit.yaml`, runs `gen-tokuff64_51200_400x128_c50_lr1e-3_flex_s42` / `_s43`: same tokenizer and standard generator, best recipe; only the codes change (32-bit pre-computed, or 64-bit on the fly); generator input and decoding stay at 32 bits. Reconstruction check: `benchmarks/2026-11-19/ricostruzione_fp64.py`.
- **Decision rule.** A difference above 4.7% on the two-seed mean = the defect matters; below = no effect on the text.
- **Results.**

| Codes | Seed 42 | Seed 43 | Mean | Entropy s42 / s43 |
|---|---|---|---|---|
| 32-bit | 65.89 | 66.62 | 66.26 | 3.939 / 3.927 |
| 64-bit (exact) | 66.42 (+0.8%) | 66.63 (+0.0%) | 66.53 (+0.4%) | 3.950 / 3.925 |

Reconstruction is the same in all combinations of 32/64-bit codes and decoding: 99.616-99.619% of tokens, 93.38-93.60% perfect stories. Codes differing between 64 and 32 bits: 13.3%. Distinct codes at levels 0-3: 1,632 / 3,059 / 3,874 / 3,956 (32-bit), 1,633 / 3,077 / 3,872 / 3,956 (64-bit).

- **Conclusion.** The defect is real but has no measurable effect on reconstruction or on text (two seeds): the "wrong" codes are near-equivalent choices. The official advantage does not come from it; with exact codes its first levels are just as full. It is a numerical curiosity (encoding that depends on the batch size), not a cause of worse quality.

## 14. Test A: generator four times longer

*2026-11-19 to 2026-11-20*

- **Question.** Does the 1.5-1.6× gap between my R12 tokenizer and the official one come from the short generator training, or from my codes and their decoding?
- **Setup.** `configs/cicli/2026-11-19_a-generatore-lungo.yaml` (seed 43 via `2026-11-20_conferme-catena.cmd`). Frozen tokenizers: official (32-bit pre-computed codes) and `mytok-12std-dati-rv_614400_2400x256_s42` (it already had the points at 51,200 and 102,400 stories). Best recipe, 409,600 stories = 3,200 × 128. Runs `gen-tokuff_409600_3200x128_c50_lr1e-3_flex_s42` / `_s43` and `gen-mytok12std-dati-rv-2400x256_409600_…`. Interrupted by a power cut; resumed from the last checkpoint.
- **Decision rule.** Ratio mine / official at 409,600 stories, with the entropy guard: ≤ 1.25 = the short generator was a large part of the gap; ≥ 1.40 = they stay apart, a stronger indication that my codes or their decoding are a limit with this recipe (not a proof that level 0 is the cause); in between = not decisive. Confirmation with seed 43: ratio ≥ 1.40 in that seed and in the mean.
- **Results.**

| Stories seen | Official | Mine | Ratio | Entropy off. / mine | Val loss off. / mine |
|---|---|---|---|---|---|
| 51,200, seed 42 | 65.89 | 106.54 | 1.62 | | |
| 102,400, seed 42 | 43.35 | 65.68 | 1.52 | | |
| 409,600, seed 42 | 26.04 ± 0.48 | 42.76 ± 1.05 | 1.64 | 3.952 / 3.965 | 1.920 / 1.946 |
| 409,600, seed 43 | 25.71 | 41.24 | 1.60 | 3.946 / 3.961 | 1.915 / 1.950 |
| 409,600, mean | 25.88 | 42.00 | 1.62 | | |

Validation loss per level at 409,600 stories (seed 42), official / mine: L1 6.52 / 5.13 · L5 2.73 / 3.05 · L11 0.39 / 0.50.

- **Conclusion.** They stay apart, on two seeds. The ratios range from about 1.50 to 1.64 across the reported budgets and seed comparisons; the 102,400-story point is lower, but the gap persists at 409,600. Increasing the generator budget did not eliminate the gap for this frozen 2,400-step tokenizer and recipe; other generator settings remain untested. This does not prove that level 0 is the cause. Validation losses are numerically close (the +1.4% comparison is for seed 42), but their target code distributions differ. These losses do not establish equal prediction quality or isolate a causal defect in the codes. In practice my tokenizer at 409,600 stories equals the official one at 102,400. For this pair the ratio at 51,200 stories already matched the one at 409,600; this holds for a large gap, not for tokenizers that are close to each other (section 11). With two-seed means where available the ratios are 1.63 at 51,200 (108.17 / 66.26) and 1.50 at 102,400 (65.68, one seed / 43.84).

## 15. Test B: two extremes on the tokenizer

*2026-11-19 to 2026-11-20*

- **Question.** Does my level-0 normalisation hinder learning? Does the tokenizer need much more training?
- **Setup.** `configs/cicli/2026-11-19_b-catena.cmd` (`_b1-norma-l0.yaml`, `_b2-training-lungo.yaml`). Base for both pairs: `mytok-12std-dati-rv_1228800_4800x256_s42` (103.61). Pair 1 changes only the normalisation (`mytok-12std-dati-rv-nonorm_1228800_4800x256_s42`). Pair 2 changes only the length (`mytok-12std-dati-rv_9830400_38400x256_s42`: same peak and final lr, cosine over the whole run, warmup 5%, restart up to step 1,200 in both). Its snapshots at steps 9,600 and 19,200 are mid-run points with the learning rate still high, not full trainings of that length. Judge: standard generator, best recipe, seed 42. Confirmation: `…_38400x256_s43` (only the training seed changes). One generator run was interrupted by a power cut and re-run from scratch.
- **Decision rule.** Against 103.61, entropy not more than 0.1 below 3.910: the new arm wins below 96.7, loses above 110.6, no measurable effect in between; it closes the gap at 82.4 or less (1.25× the official 65.89). A win between 82.4 and 96.7 needs a second tokenizer seed. In pair 2 only the end point decides. Confirmation: seed 43 below 96.7 and the two-seed mean below the base by more than 4.7%.
- **Results.**

| Tokenizer | Gen. PPL | Entropy | vs base | Ratio to official | Perfect stories | Codes in use, levels 0 / 1 / 2 / 3 |
|---|---|---|---|---|---|---|
| 4,800 steps (base) | 103.61 ± 2.25 | 3.910 | — | 1.57 | 59.9% | 91 / 551 / 1,103 / 1,588 |
| 4,800 steps, no normalisation | 115.28 ± 2.34 | 3.913 | +11.3% | | 59.8% | 305 / 562 / 1,373 / 1,953 |
| snapshot at step 9,600 | 95.15 ± 1.76 | 3.902 | −8.2% | 1.44 | 71.9% | 186 / 943 / 1,707 / 2,259 |
| snapshot at step 19,200 | 90.27 ± 2.73 | 3.925 | −12.9% | 1.37 | 80.6% | 361 / 1,254 / 2,092 / 2,671 |
| 38,400 steps, seed 42 | 91.46 ± 1.66 | 3.934 | −11.7% | 1.39 | 82.7% | 500 / 1,447 / 2,389 / 2,942 |
| 38,400 steps, seed 43 | 93.23 ± 2.46 | 3.941 | | | 82.0% | 501 / 1,442 / 2,369 / 2,923 |
| 38,400 steps, mean | 92.35 | | −10.9% | 1.39 (against the two-seed official mean, 66.26) | | |

Largest code norm: 20 with normalisation, 32,986 without (75 at step 1,600, 10,849 at step 3,200). Generator validation loss: 3.809 (base), 4.020 (no normalisation), 3.954 → 4.033 → 4.015 along the long run; it rises while the text improves.

- **Conclusion.** Removing the normalisation loses (one tokenizer seed): the code scale drifts and level 0 uses 3.4 times more codes, but the text is worse. Longer training wins, confirmed on two tokenizer seeds, but does not close the gap: the ratio goes from 1.57 to 1.39, about a third of the distance (12.2 points of 37.7). I measure no further gain after the 19,200-step snapshot (90.27 and 91.46 are equal within noise); this rests on intermediate snapshots of one run (seed 42) with the learning rate still decaying, so it is not proof of a plateau. The two 38,400-step tokenizers are almost identical internally; the base has one tokenizer seed. Code counts do not decide pairwise: level-0 codes rise from 361 to 500 with no change in the text, and the no-normalisation arm has more codes and worse text. Across all my tokenizers, however, overall code usage does rank them, while reconstruction does not (section 16). A gap of about 1.4× remains: not closed by training up to 38,400 steps (the paper reports 12.5 times more stories for its tokenizer, so tokenizer training remains a possible explanation) while the tested changes to batch size, normalisation and numerical precision did not eliminate the gap. The generator-budget sweep used the shorter 2,400-step tokenizer and therefore does not directly explain this 1.4× residual gap. Unverified candidates: loss weights, codebook update, large batch together with long training.

## 16. Where are my codes fragile

*2026-11-20*

- **Question.** Generated-text perplexity remains about 1.6 times higher on the 2,400-step tokenizer despite numerically close validation losses (section 14); losses across different code distributions do not establish equal prediction quality. Does a wrong code damage the decoded text more in my tokenizer, and at which level?
- **Setup.** No training; scripts and raw results in `benchmarks/2026-11-20/`. On 4,096 validation stories: encode, corrupt some codes, decode, compare. *Swap* = the code of another random story at the same level and position, on 25% of positions, one level at a time (also on all levels at 5% and 10%). Main measure: damage per changed code = extra wrong tokens over the clean reconstruction, divided by the codes actually changed. Tokenizers: official (32-bit), mine at 4,800 and 38,400 steps; for the correlation, the 11 twelve-level tokenizers with a standard generator (best recipe, seed 42).
- **Decision rule.** Damage per changed code, mine (4,800 steps) against official, per level: ≥ 1.5× at some level = my codes are fragile there, a concrete candidate; within 1.25× at all levels = fragility does not explain the gap; in between = not decisive. Two additions, each rule written before its data: the generator ignores level 0 if its loss rises by less than 0.02 when level 0 comes from another story; rank correlation of fragility with Gen. PPL: ρ ≥ 0.8 = follows the text, ρ ≤ 0.5 = does not, in between = weak, read also on my 10 tokenizers alone.
- **Results.** Extra wrong tokens per changed code (128 tokens per story):

| Level (codes per story) | Official | Mine, 4,800 steps | Mine, 38,400 steps |
|---|---|---|---|
| 0 (1) | 0.078 | 5.09 (65×) | 7.20 (93×) |
| 1 (8) | 0.000 | 0.004 | 0.001 |
| 2-5 | 0.000-0.003 | 0.000-0.004 | 0.001-0.005 |
| 6 (52), 7 (64) | 0.003, 0.009 | 0.008, 0.019 | 0.006, 0.015 |
| 8-10 | 0.001-0.002 | 0.003-0.008 | 0.002-0.004 |
| 11 (128) | 0.017 | 0.039 | 0.020 |

Generator loss increase with level 0 taken from another story: official tokenizer +0.34 (generator at 51,200 stories) and +0.53 (409,600); mine +0.25 (4,800 steps), +0.25 (38,400 steps), +0.29 (2,400 steps, generator at 409,600).

| Tokenizer | Gen. PPL | Swap 5% | Swap 10% | 10% without level 0 | Level 0 only |
|---|---|---|---|---|---|
| Official | 65.89 | 0.27% | 1.09% | 1.04% | 0.07% |
| Random init, 2,400 steps | 219.24 | 0.99% | 2.83% | 2.52% | 2.64% |
| R1, 2,400 steps | 116.97 | 0.66% | 1.97% | 1.76% | 1.76% |
| R12, 2,400 steps | 106.54 | 0.71% | 2.03% | 1.68% | 3.02% |
| R12, 4,800 steps | 103.61 | 0.67% | 1.92% | 1.44% | 3.98% |
| R12, 4,800 steps, no normalisation | 115.28 | 0.63% | 1.85% | 1.50% | 2.96% |
| R12, batch 1,024 | 98.29 | 0.64% | 1.91% | 1.74% | 1.15% |
| R12, batch 4,096 | 100.36 | 0.91% | 2.46% | 2.44% | 0.05% |
| R12, snapshot at step 9,600 | 95.15 | 0.66% | 1.97% | 1.39% | 4.78% |
| R12, snapshot at step 19,200 | 90.27 | 0.62% | 1.81% | 1.16% | 5.35% |
| R12, 38,400 steps | 91.46 | 0.62% | 1.80% | 1.14% | 5.53% |

Spearman correlation with Gen. PPL (all 11 / my 10): clean reconstruction error +0.59 / +0.46; swap 5% +0.68 / +0.58; swap 10% +0.74 / +0.65; 10% without level 0 +0.81 / +0.75; level 0 only −0.21 / −0.55. Later analysis of the same 10 tokenizers of mine (from each `export/export.json`): mean fraction of codes in use over all levels −0.90 (−0.83 without the two snapshots); level-0 codes in use alone −0.76; perfect stories −0.48.

- **Conclusion.** By the first rule my codes exceed 1.5× at level 0 and at every level from 3 to 11 except level 4 (1.3×), but in absolute terms only level 0 matters.
  1. Aggregate sensitivity to the tested random errors at levels 1-11 is close to the official tokenizer (1.14% vs 1.04%, 1.10×) while text perplexity remains 1.39 times higher. This does not rule out per-level effects or sensitivity to the generator's actual errors. Their fragility partly follows quality among my tokenizers (ρ 0.75, "weak" by the rule; 0.81 with the official one) and falls with long training: it is part of what long training improves, not what is left.
  2. Level 0 plays a different role. In the official tokenizer its code hardly changes the decoded text (0.07% of tokens) while the generator relies on it heavily: a "plan" rather than content. In my 4,800- and 38,400-step tokenizers it carries content (4.0-5.5% of tokens; 1.8-5.5% across my batch-256 tokenizers) and the generator relies on it less. No generator ignores it.
  3. That difference is a candidate, not a demonstrated cause, and there is evidence against it. Among my tokenizers more content in level 0 does not go with worse text (ρ −0.55 over the 10; −0.14 without the two snapshots of the long run): long training raises both content at level 0 and quality. And the batch-4,096 tokenizer has an inert level 0 (0.05%), like the official one, yet its text (100.36) is only as good as that of the 4,800-step tokenizer (103.61, a difference within noise), far from 65.89.
  4. Reconstruction does not rank tokenizers: the batch-4,096 one gets 6.2% of tokens wrong and generates as well as the 4,800-step one (0.7%). Overall code usage does rank them, with pairwise exceptions such as the arm without level-0 normalisation (more codes in use, worse text). This is a rank correlation over 10 tokenizers, each trained once, two of them snapshots of one run.

  Limits: no training; one seed per tokenizer; random errors are not a generator's real errors, so this measures the sensitivity of decoding. Not run: a tokenizer whose level 0 does not contribute to decoding, judged with a generator.

## 17. Dead-code restart threshold relative to each level

*2026-11-22*

- **Question.** The dead-code restart of R12 uses one fixed threshold (usage statistic below 0.1) at every level. At the coarsest levels a code used at the normal, uniform rate may fall below it. Does this keep level 0 nearly empty, and does a threshold relative to each level help the generated text?
- **Setup.** First a check without training: the EMA usage statistics (`ema_cluster_size_<i>`) of the R12 checkpoint `mytok-12std-dati-rv_614400_2400x256_s42` at step 2,400, read with `evaluation/soglia_riavvio_per_livello.py`, and the per-level code usage in the logs of that run and of the 38,400-step run. Then one tokenizer, `mytok-12std-dati-rvrel_614400_2400x256_s42`: identical to R12 at 2,400 steps except `tokenizer.rimedi.riavvio_soglia_relativa=true` (threshold = 0.1 × vectors seen per step / 4,096 codes: 0.00625 at level 0, 0.05 at level 1, 0.8 at level 11). Judge: standard generator, best recipe, seed 42 (`configs/cicli/2026-11-22_soglia-relativa.yaml`). First training run on Linux; the R12 baseline was trained on Windows 10, so small numerical differences are possible.
- **Decision rule.** Against R12 seed 42 (106.54), 6.7% between single runs: wins below 99.4, loses above 113.7, no measurable effect in between; entropy guard as usual. Codes in use at levels 0-2 reported, Gen. PPL decides.
- **Results.** Check without training (R12, batch 256):

| Level | Vectors per step | Mean statistic per code if usage were uniform | Codes below 0.1 |
|---|---|---|---|
| 0 | 256 | **0.0625** | 4,078 / 4,096 |
| 1 | 2,048 | 0.50 | 3,914 |
| 2 | 4,096 | 1.00 | 3,585 |
| 3 | 6,144 | 1.50 | 3,148 |
| 11 | 32,768 | 8.00 | 258 |

Level-0 codes in use in the 2,400-step run: 0.22% at step 800 (restart active), 0.27% at 1,600, 0.54% at 2,400 (restart ended at 1,200). In the 38,400-step run level 0 keeps filling after the restart ends: 2.4% at step 4,800, 12.2% at 38,400.

| Tokenizer | Gen. PPL | Entropy | Codes in use L0 / L1 / L2 at step 2,400 | Perfect stories |
|---|---|---|---|---|
| R12, fixed threshold (seed 42 / 43 of the generator) | 106.54 / 109.80 | 3.873 / 3.870 | 0.54% / 9.5% / 19.5% | 39.9% |
| R12, relative threshold (seed 42) | **114.90** (+7.8%) | 3.867 | 0.49% / 8.2% / 18.8% | 35.3% |

- **Conclusion.** The mechanism is real: at level 0 the fixed threshold is above the uniform share of a code (0.0625 < 0.1), so while the restart is active it is expected to replace all but the most used level-0 codes. Making the threshold relative does not help: it loses by the rule (one tokenizer, one generator seed) and level 0 does not fill. The fixed threshold is therefore not what keeps level 0 nearly empty, and the remaining 1.39× gap stays unexplained. The relative threshold also restarts more codes at the fine levels (threshold 0.8 at level 11), which may explain the small loss; that is not tested separately. The option stays in the code, off by default.

## 18. Codebook EMA decay matching the official memory

*2026-11-22*

- **Question.** With batch 256 and EMA decay 0.95 per step, a code's usage statistic remembers about 16 times fewer stories than in the official tokenizer (batch 4,096, same decay). Does matching that memory (0.95^(256/4,096) ≈ 0.9968) fill the coarse levels and improve the text?
- **Setup.** `mytok-12std-dati-rv-d9968_614400_2400x256_s42`: identical to R12 at 2,400 steps except `tokenizer.vqvae_overrides.vector_quantizer_config.decay=0.9968` at every level. The restart keeps its fixed threshold and end step; with the slower decay a restarted code needs about 720 steps instead of about 45 to fall below the threshold, a side effect of the same variable. Judge: standard generator, best recipe, seed 42 (`configs/cicli/2026-11-22_decay-ema.yaml`). Trained on Linux.
- **Decision rule.** Same as section 17: wins below 99.4, loses above 113.7.
- **Results.**

| Tokenizer | Generator val loss | Gen. PPL | Entropy | Perfect stories |
|---|---|---|---|---|
| R12, decay 0.95 (generator seed 42 / 43) | 3.875 / 3.917 | 106.54 / 109.80 | 3.873 / 3.870 | 39.9% |
| R12, decay 0.9968 (seed 42) | 4.301 | **157.80** (+48%) | 3.796 | 14.4% |

Mean fraction of codes in use: 22% at step 1,600 and 27% at 2,400 (R12: 45% at step 1,600); level 0 at 0.24% at step 1,600.

- **Conclusion.** Loses clearly (one seed, far beyond the noise). With the long memory the codebooks move too slowly for a 2,400-step run; at this budget the short memory of decay 0.95 helps rather than hinders. Matching the official per-story memory is not a remedy for the gap at 2,400 tokenizer steps. Untested: the long memory together with a much longer tokenizer training.

## 19. A looped generator

*2026-11-22*

- **Question.** A generator whose middle block of layers is applied several times with the same weights (a looped or shared-layer transformer; prior work includes the Universal Transformer [Dehghani et al. 2019], looped masked diffusion language models [Lee et al. 2026, arXiv:2605.26106] and NVIDIA's Dory1.0-4B [Fishman et al. 2026, arXiv:2611.03998], of the Nemotron-Labs-Dory family) — does it generate as well as the standard generator at equal stories seen? This is the prerequisite for growing a generator in depth (sections 20-22).
- **Setup.** New option `cicli: {prima, blocco, ripetizioni, dopo}` in `generator/stage2.py` (`null` = standard generator): `prima` layers, then a block of `blocco` layers applied `ripetizioni` times, then `dopo` layers. Each repetition is a distinct module with its own key-value cache at generation time; its parameters are the same tensors as the first repetition, so the optimiser updates them once. Name suffix `cicli<prima>-<blocco>x<ripetizioni>-<dopo>`. Official tokenizer, best recipe, 51,200 stories, seed 42 (`configs/cicli/2026-11-22_cicli-generatore.yaml`). Variants: 4 + 2×2 + 4 (12 applied layers, equal compute, 10 layers of weights); 4 + 4×2 + 4 (16 applied, +33% compute, same weights as 12 layers); 4 + 4×3 + 4 (20 applied, +67%).
- **Decision rule.** Against the 12-layer generator seed 42 (65.89), 6.7% between single runs: wins below 61.48, loses above 70.30, tie in between; entropy guard. If only the variants with more compute win, a standard generator of equal compute is needed before crediting the loop.
- **Results.**

| Generator | Parameters | Applied layers | Val loss | Gen. PPL | Entropy | Sequences/s |
|---|---|---|---|---|---|---|
| 12 layers, standard (seed 42 / 43) | 88.6M | 12 | 3.302 / 3.269 | 65.89 / 66.62 | 3.939 / 3.927 | 104 / 111 |
| 4 + 2×2 + 4 | 74.4M | 12 | 3.360 | 64.18 (−2.6%) | 3.940 | 109 |
| 4 + 4×2 + 4 | 88.6M | 16 | 3.309 | 64.85 (−1.6%) | 3.947 | 84 |
| 4 + 4×3 + 4 | 88.6M | 20 | 3.300 | 64.43 (−2.2%) | 3.936 | 68 |

- **Conclusion.** All three tie (one seed). 4 + 2×2 + 4 keeps the quality with 16% fewer parameters and the same compute: the loop does no measurable harm at this budget. More repetitions, and so more compute, give no visible gain at 51,200 stories. The first evaluation of the 16- and 20-layer variants failed because `evaluation/gen_ppl_run.py` built the model with the 12 layers of the official configuration; it now uses `prima + blocco × ripetizioni + dopo` layers. The exported weights have one entry per applied layer (the tied tensors appear under every repetition and share storage in the file), so a standard generator of that depth, loading them, computes the same function. Only those two evaluations were repeated; no training was repeated. Limits: one seed for the looped variants; the 12-layer baselines were trained on Windows 10 (v0.1) and the looped runs on Linux.

## 20. Growing the looped generator

*2026-11-22*

- **Question.** Train 4 + 4×2 + 4 with only the first repetition active (12 applied layers) for half the run, then switch on the second repetition as an exact copy of the trained block. Does it reach the same model trained with 16 applied layers from the start, at equal stories seen?
- **Setup.** New option `cicli.crescita_al_passo: k` (`generator/stage2.py`, `generator/train_generator.py`): before step k the repetitions after the first return their input unchanged; from step k they apply the shared block. Because the weights are tied, the new repetition starts as an exact copy of the trained block; the switch is not function-preserving. The state follows the trainer's step, including on resume. One cosine learning-rate curve over the 400 steps: no restart or new warm-up at the switch. Name suffix `-cresce<k>`. GPU check before the run: with the repetition switched off the loss equals that of a model with only the 12 blocks (8.357138 = 8.357138); switched on it changes (8.358944). Compute, counted in applied layers averaged over steps: 14 against 16, about 87%. `configs/cicli/2026-11-22_crescita.yaml`, seed 42.
- **Decision rule.** Against 4 + 4×2 + 4 from scratch (64.85), 6.7%: growth holds below 69.20, is better below about 60.5 (60.51), loses above 69.20; entropy guard; one seed.
- **Results.**

| Generator | Applied layers on average | Val loss | Gen. PPL | Entropy |
|---|---|---|---|---|
| 12 layers, standard (seed 42 / 43) | 12 | 3.302 / 3.269 | 65.89 / 66.62 | 3.939 / 3.927 |
| 4 + 4×2 + 4 from scratch | 16 | 3.309 | 64.85 | 3.947 |
| Grown: 12 applied until step 200, then 16 | 14 | 3.283 | **60.91** (−6.1%) | 3.946 |

The training loss, logged every 10 steps, does not jump at the switch: 5.24 at step 200 (before the switch), 5.23 at step 210.

- **Conclusion.** Growth holds and narrowly misses the "better" threshold (one seed). A short run could favour growth as a curriculum (a simpler model learns faster first) and the advantage could vanish with longer training or another seed. Section 21 tests both. Confound: upstream scales the initial standard deviation of residual projections by `n_layer`, and the looped model is built with `n_layer` = 16 even while 12 layers are active, so before the switch it is not identical to the standard 12-layer model; its initial weights are identical to those of 16 from scratch with the same seed.

## 21. Growth: second seed, three stages, 409,600 stories

*2026-11-22 to 2026-11-23*

- **Question.** Does the advantage of section 20 hold with a second seed, with three stages (12 → 16 → 20 applied layers) and with eight times more training?
- **Setup.** New option `cicli.crescita_ai_passi: [k2, k3]`: repetition 2 switches on at step k2, repetition 3 at k3 (suffix `-cresce<k2>-<k3>`). GPU check: at each stage the loss equals that of the model with only the active blocks (8.359425 and 8.360371). One cosine learning-rate curve over the whole run. Official tokenizer, best recipe. Short chain (51,200 stories, `configs/cicli/2026-11-22_crescita-conferma-corta.yaml`): 16 from scratch seed 43; grown 12 → 16 at step 200 seed 43; grown 12 → 16 → 20 at steps 133 and 266, seed 42. Long chain (409,600 stories = 3,200 × 128, `…_crescita-conferma-lunga.yaml`, seed 42): 16 from scratch; grown 12 → 16 at step 1,600; grown 12 → 16 → 20 at steps 1,067 and 2,133. The 12-layer generators at 409,600 stories come from section 14. An unplanned shutdown stopped the chain during the long grown 12 → 16 run, which had reached step about 430; it was resumed from its checkpoint at step 267 (before its switch step at 1,600) and the repeated steps were recomputed.
- **Decision rule.** Seed 43: two-seed mean of grown 12 → 16 against two-seed mean of 16 from scratch, 4.7%: better, tie or worse. Three stages (short): against 20 from scratch (64.43), better below 60.11, worse above 68.75. Long: against 16 from scratch at 409,600 stories (unknown at the time), 6.7% either way; same rule for three stages; the 12-layer generator reported as well. Entropy guard throughout. If growth only ties at 409,600 stories, the short-run advantage was a curriculum effect and growth remains useful as "grows without losing quality".
- **Results.** 51,200 stories:

| Generator | Seed 42 | Seed 43 | Mean |
|---|---|---|---|
| 12 layers, standard | 65.89 | 66.62 | 66.26 |
| 16 from scratch | 64.85 | 66.25 | 65.55 |
| Grown 12 → 16 at step 200 | 60.91 | **68.25** | 64.58 |
| 20 from scratch | 64.43 | — | — |
| Grown 12 → 16 → 20 at steps 133, 266 | 62.46 | — | — |

409,600 stories, seed 42:

| Generator | Gen. PPL | Entropy |
|---|---|---|
| 12 layers, standard (seed 42 / 43) | 26.04 / 25.71 | 3.952 / 3.946 |
| 16 from scratch | 25.20 | 3.964 |
| Grown 12 → 16 at step 1,600 | 24.78 (−1.7%) | 3.955 |
| Grown 12 → 16 → 20 at steps 1,067, 2,133 | 24.53 (−2.7%) | 3.952 |

Entropies of the new short runs: 3.933-3.947.

- **Conclusion.** The −6.1% of section 20 is not confirmed: the second seed of the grown model scores 68.25, and the two-seed means tie (−1.5%). At this short budget growth varies much more between seeds (60.91 / 68.25) than the standard models do (65.89 / 66.62). Three stages tie with 20 from scratch (−3.1%, one seed). At 409,600 stories both grown models tie with 16 from scratch by the rule. By the rule written before the runs, the tie at 409,600 stories means the short-run advantage is not supported at the longer budget; the grown models remain slightly ahead, which is consistent but not significant. Grown 12 → 16 → 20 ends at 20 applied layers, but no 20-layer model was trained from scratch at 409,600 stories (at 51,200 stories, one seed: 62.46 against 64.43). The second seed of the long runs is in section 22. Limits and confounds (initialisation scaled by the full number of applied layers, Windows versus Linux baselines, shared data order and references, thresholds from 51,200 stories) apply here too and are listed in section 22.

## 22. Growth at 409,600 stories: second seed

*2026-11-23*

- **Question.** Does the small advantage of growth at 409,600 stories (section 21, seed 42) hold with seed 43? This decides how v0.2 describes the result.
- **Setup.** `configs/cicli/2026-11-23_crescita-lunga-s43.yaml`: the three long runs of section 21 with `train.seed=43`. An unplanned shutdown stopped the 16-from-scratch run, which had reached step about 2,260; it was resumed from its checkpoint at step 2,141 and the repeated steps were recomputed. That run also shared the CPU with an unrelated data-preprocessing job for part of its training.
- **Decision rule.** Written before the seed-43 runs, but after the seed-42 results at 409,600 stories (section 21) were known. The comparison of grown 12 → 16 → 20 against the 12-layer generator was added at that point, when seed 42 had already shown −5.2%. Two-seed means, 4.7%: grown 12 → 16 against 16 from scratch; grown 12 → 16 → 20 against 16 from scratch and against the 12-layer generator (25.88): better, tie or worse. "Grows without losing quality" holds if no grown model is worse than the model trained from scratch; "growth improves quality" only if a grown model is better beyond the threshold. Entropy guard.
- **Results.**

| Generator | Applied layers on average | Seed 42 | Seed 43 | Mean | vs 16 from scratch |
|---|---|---|---|---|---|
| 12 layers, standard | 12 | 26.04 | 25.71 | 25.88 | +3.1% |
| 16 from scratch (4 + 4×2 + 4) | 16 | 25.20 | 25.00 | 25.10 | — |
| Grown 12 → 16 at step 1,600 | 14 | 24.78 | 24.25 | 24.52 | −2.3% |
| Grown 12 → 16 → 20 at steps 1,067, 2,133 | 16 | 24.53 | 23.81 | **24.17** | −3.7% |

Entropies 3.945-3.964; generator validation losses 1.890-1.920. Peak memory allocated by PyTorch: 7.0 GiB (12 and 16 applied layers), 8.1 GiB (20). Training time, summed over the logged intervals (stories / measured throughput), excluding pauses and repeated steps:

| Generator | Seed 42 | Seed 43 |
|---|---|---|
| 12 layers, standard | 61.5 min | 61.2 min |
| 16 from scratch | 78.8 min | 83.5 min (shared the CPU; resumed) |
| Grown 12 → 16 | 76.7 min (resumed) | 72.6 min |
| Grown 12 → 16 → 20 | 80.5 min | 81.7 min |

End to end, including validation and compilation, uninterrupted looped runs took 74-84 minutes (`results/RUNS.md`; 88 for the resumed 16-from-scratch run).

- **Conclusion.** By the rule: grown 12 → 16 ties with 16 from scratch (−2.3%) with 12.5% fewer applied layers (measured training time 3-13% lower in these runs); grown 12 → 16 → 20 ties with 16 from scratch (−3.7%) with the same average number of applied layers; grown 12 → 16 → 20 is better than the 12-layer generator (−6.6%), but spends more compute (16 applied layers on average against 12) and that comparison was added after seed 42 was known. No grown model is worse, so the supported statement is that **a looped NCM generator can be grown in depth during training without a measurable loss of quality (no difference beyond the 4.7% two-seed threshold), at equal or lower compute counted as applied layers averaged over steps**. "Growth improves quality" at equal compute does not pass the threshold. Both two-seed comparisons with 16 from scratch are ties; each single-seed comparison is within the 6.7% single-run threshold (the largest is seed 43 of grown 12 → 16 → 20, −4.8%); all four favour growth, and the two seeds agree within 0.2-0.7: a consistent observation, not a significant one.

  Limits and confounds: (a) upstream scales the initial standard deviation of residual projections by `n_layer`, and looped models are built with `n_layer` = applied layers at full depth (16 or 20) even while 12 are active; a grown model before its switch is therefore not identical to the standard 12-layer model, and grown 12 → 16 → 20 (`n_layer` 20) differs in initialisation from 16 from scratch (`n_layer` 16). The clean comparison is grown 12 → 16 against 16 from scratch: identical initial weights, same seed, same system and code. (b) The 12-layer baselines were trained and evaluated on Windows 10 in v0.1, all looped runs on Linux. (c) Training seeds change initialisation and corruption and dropout noise, but the data order is identical in every run, and for each seed both grown runs share the same from-scratch reference: the four comparisons are not independent, and the seed spread probably underestimates run-to-run variance. (d) The 4.7% and 6.7% thresholds were derived from the seed noise of standard generators at 51,200 stories and are reused at 409,600. (e) No 20-layer model was trained from scratch at 409,600 stories. (f) One tokenizer (the official October 2026 release), one block size and one set of switch steps; compute counted as applied layers, not measured FLOPs; 409,600 stories is still far below the paper's generator budget.

  Prior work: growing a looped transformer by increasing the number of loops during training is not new; Chen et al. (2026, arXiv:2609.19107) state that looping "provides a mechanism for model growth, by increasing the number of loops during training", and UpLoop (Liang et al. 2026, arXiv:2610.41720) grows depth by copying learned layers and later loops a shared middle block. Depth growth by stacking goes back to Gong et al. (2019) and Du et al. (2024). What is new here is only the measurement on an NCM generator at this budget on a 12 GB GPU.

## 23. A mixed dataset and its BPE

*2026-11-23 · new in v0.3*

- **Question.** Can a dataset several times larger than TinyStories be prepared on the study machine in the format the training code already reads, with a BPE vocabulary of its own that the upstream code encodes in exactly the same way?
- **Setup.** Three sources: TinyStories (the authors' pre-tokenised files, decoded back to text with their BPE; apparently TinyStoriesV2-GPT4, inferred from the number of stories; licence CDLA-Sharing-1.0), SimpleStories (`SimpleStories/SimpleStories`, Finke et al., 2025, arXiv:2504.09184, MIT; column `story`, its `test` split used as validation) and the `stories` subset of Cosmopedia (`HuggingFaceTB/cosmopedia`, Apache-2.0; column `text`; 2 of 256 values of a hash of the text go to validation). Steps, all on CPU: `scripts/scarica_dataset_mix.sh` (download), `data/mix/prepara_testi.py` (texts stripped, empty texts and exact duplicates removed per source), `data/mix/allena_bpe.py` (byte-level BPE of 8,192 tokens trained with the `tokenizers` library on an 11.0% sample of the stories of each source, about 2 GB of text, with the pre-tokenisation regex of the upstream encoder; converted to the authors' pickle format: 0 = end of text, 1 = padding, 256 bytes, 7,934 merges), `data/mix/tokenizza.py` (every story tokenised, closed by an end-of-text token and cut into pieces of at most 128 tokens; a last piece shorter than 16 tokens is not made, and those tokens are lost to truncation), `data/mix/valida_alternata.py` (validation file with the three sources in turn). A piece is one training row; `train_fonte.npy` records its source.
- **Decision rule.** Not a comparison. Acceptance checks: on held-out stories the encoding of the `tokenizers` library and that of `third_party/ncm/tokenization/bpe_tokenizer.py` must be identical token for token and decode back to the exact text; the training loader must read the whole file.
- **Results.**

| Source | Stories (train) | Removed: empty / duplicate | Mean characters | Tokens with end-of-text | Tokens per story | Pieces | Pieces per story | Validation stories |
|---|---|---|---|---|---|---|---|---|
| TinyStories | 2,717,494 | 205 / 1 | 804 | 557,744,527 | 205.2 | 5,599,532 | 2.06 | 27,630 |
| SimpleStories | 2,115,671 | 0 / 25 | 1,237 | 620,051,460 | 293.1 | 5,705,214 | 2.70 | 21,371 |
| Cosmopedia stories | 4,954,049 | 0 / 0 | 2,717 | 3,006,324,443 | 606.8 | 25,366,898 | 5.12 | 38,915 |
| **Total** | **9,787,214** | | | **4,184,120,430** | | **36,671,644** | | 87,916 |

Share of the pieces: TinyStories 15.3%, SimpleStories 15.6%, Cosmopedia 69.2%. 26.7% of the pieces open a story (9,787,214); the others continue one. 76.7% of the pieces are full (128 tokens); 99.8% of all tokens fall inside a piece. Cosmopedia stories by declared audience (train and validation together): general 3,706,833, young children 1,286,131; five formats (life lessons, children, Reddit-style, morality, forums). BPE check: 666 validation stories per source, 0 different encodings, exact decoding (`results/data_mix/bpe_verifica.json`). On TinyStories the new BPE uses 205.2 tokens per story against 199.7 for the official BPE (+2.8%). Times on a four-core CPU: text extraction about 4 minutes, BPE training 221 s, tokenisation about 42 minutes with three threads (peak memory 1.9 GB).

- **Conclusion.** The mix has 3.6 times the stories of TinyStories and 13.5 times as many training rows, in the same file format. Limits and incidents. (a) Cosmopedia is 69% of the pieces and is mostly written for a general audience: the mix is not a larger TinyStories. (b) Only about a quarter of the rows are story openings; a generator trained on all of them also learns to write text that starts mid-story, which a judge model reads without context. (c) Three attempts at tokenisation failed before the fourth succeeded: the first was cut by an unplanned shutdown, the next two were killed for lack of memory (the second of them at a 5 GB limit): pyarrow's `iter_batches` kept the compressed data already read in memory, about 0.11 GB more per 100,000 Cosmopedia stories. The script now reads one row group at a time and stays at 1.9 GB; it also writes one part per source and skips finished parts when restarted. (d) An earlier note of mine had compared 199.8 tokens (a validation sample, new BPE) with 199.7 (training mean, official BPE) and concluded the two BPEs were equally compact; that comparison was invalid, the right figure is +2.8%. (e) The interleaved validation file was first made by hand; `data/mix/valida_alternata.py` reproduces it byte for byte. (f) Re-running the BPE training on the same texts gave byte-identical files on the study machine (checked on 30 November 2026); the vocabulary used is in `data/mix/base/`.

## 24. First tokenizer on the mix

*2026-11-23 to 2026-11-24 · new in v0.3*

- **Question.** Does the best tokenizer recipe of v0.1 (R12, 38,400 steps) give a usable tokenizer on the mixed dataset?
- **Setup.** `mytok-12std-dati-rv-mix_9830400_38400x256_s42`: 12 levels with the official spacing, codebooks initialised from data, dead-code restart until step 1,200, 38,400 steps × 256 = 9,830,400 pieces (27% of one pass over the mix), lr 5e-4 → 5e-5 on a cosine curve, warm-up 1,920 steps, seed 42, `base_config=data/mix/base/config.yaml` (the authors' architecture, the BPE of the mix), `data.dir=data/mix/bpe8192`. Snapshots at steps 9,600 and 19,200. Validation: the first 4,096 stories of the interleaved validation file, that is 1,366 + 1,365 + 1,365 story openings truncated to 128 tokens; training also sees pieces that start mid-story, validation only openings. The suffix `-mix` was added to run names so that the run could not be confused with the TinyStories tokenizer of the same settings. A 50-step trial before the run checked training, evaluation, export and loading in the upstream code. Paused once at step 20,678 and resumed.
- **Decision rule.** None: there is no external reference on the mix and this run is a baseline. Recorded: reconstruction, codes in use at levels 0-2, their course at the snapshots. Expected beforehand: lower reconstruction than on TinyStories, because the text is more varied. Quality is judged only with a generator (section 25).
- **Results.**

| Step | Tokens correct | Perfect stories | Codes in use L0 / L1 / L2 | Mean over levels |
|---|---|---|---|---|
| 9,600 (snapshot) | 99.73% | 73.9% | 2.9% / 10.9% / 25.3% | 59.7% |
| 19,200 (snapshot) | 99.87% | 85.4% | 3.5% / 12.7% / 31.3% | 61.6% |
| 38,400 | 99.90% | 88.9% | 4.2% / 14.0% / 36.2% | 63.0% |

Exported tokenizer loaded in the upstream code: identical codes. Training time 3.2 hours (about 850 pieces per second, 5.5 GiB).

- **Conclusion.** The recipe trains on the mix without changes. Against expectation, reconstruction is higher than for the same recipe on TinyStories (88.9% against 82.7% perfect stories, on different validation sets), while the coarse levels are emptier (4% / 14% / 36% against 12% / 35% / 58%). One tokenizer, one seed. Reconstruction says nothing yet about generated text.

## 25. Phase 1 on the mix: short tests and the real-text reference

*2026-11-24 · new in v0.3*

- **Question.** With the short budgets of v0.1, which tokenizer choices look best on the mix: number of levels (8, 12, 16), code corruption during tokenizer training, balanced sources? Does a tokenizer trained on the mix do as well on TinyStories as one trained on TinyStories only? Why does the 38,400-step tokenizer give worse text than a 2,400-step one, and what is the Gen. PPL of real text?
- **Setup.** Tokenizers: R12, 2,400 steps × 256 = 614,400 pieces (1.7% of one pass), seed 42: 12 levels (official spacing), 8 and 16 levels (linear spacing, as in section 10), 12 levels with code corruption (`-corr`), 12 levels with the three sources drawn in equal shares (`-bil`, `data.pesi_fonti=[1,1,1]`). Code corruption (`tokenizer.corruzione_codici`, new): in each story a fraction r, drawn uniformly between 0 and 1, of the codes of levels 1-11 is replaced by random codes, and the decoder must also reconstruct the story from these codes (straight-through input, loss weight 0.5). It follows the `code_corruption` option of the authors' LM1B tokenizer configurations (`config/eval/lm1b-small.yaml`, `-medium`, `-large`; their TinyStories configuration does not use it) and ja-ncm (github.com/ronantak/ja-ncm, a training implementation with Japanese models, commits signed by Ronan Takizawa), from which the loss weight 0.5 is taken. Judge: standard generator, best recipe, 51,200 pieces (400 × 128); the 16-level generator with micro-batch 8 × 16 for memory, as in section 10. Three cycles: `configs/cicli/2026-11-24_mix-f1a.yaml` (levels, and the 38,400-step tokenizer of section 24 as an anchor), `…_mix-f1b.yaml` (code corruption, balanced sources, and the "hook" to TinyStories: a generator trained only on the pieces of the mix that open a TinyStories story, `data.solo_fonte=0 data.solo_inizi=true`, 2,717,494 pieces, suffix `ts-inizi`), `…_mix-tok-lungo.yaml` (generators on the snapshots at 9,600 and 19,200 steps of the tokenizer of section 24; snapshots still have a high learning rate and are not tokenizers trained for that long). Real text: `evaluation/genppl_testo_vero.py` (new) scores 1,280 real training pieces per group (5 × 256) with GPT-2 large through the same upstream function as generated samples, and computes the same unigram entropy.
- **Decision rule.** Written before each cycle. Levels, code corruption, balanced sources: reference = 12 levels at 2,400 steps, mean of generator seeds 42 and 43; a variant is discarded if it is more than 6.7% above it, otherwise it stays in the race; the two best were to go to a confirmation at a medium budget with two seeds ("short tests serve to discard, not to pick the winner"). Anchor: difference to the reference reported (on TinyStories the longer tokenizer had been about 11% better). Hook: "does as well as the TinyStories tokenizer" if within 6.7% of 106.54 (2,400 steps) and 91.46 (38,400 steps). Snapshots: if the text gets worse monotonically from 9,600 steps on, the long tokenizer "as it is" is to be dropped for the long run and the cause understood; if there is a minimum, the long run stops at that exposure. Real text: no rule; as a check, TinyStories story openings should score close to the paper's 9.67, and "if it is very different the script does not reproduce the protocol and the numbers of the mix are not to be used". Entropy guard as usual.
- **Results.** Generator of 51,200 pieces trained on the mix. Reference: 900.9 (929.12 / 872.75, a 6% spread); discard threshold 961.3.

| Tokenizer (2,400 steps unless stated) | Tokens / perfect stories | Gen. PPL | vs reference | Entropy | By the rule |
|---|---|---|---|---|---|
| 12 levels (generator seed 42 / 43) | 98.46% / 24.2% | 929.12 / 872.75 | — | 3.939 / 3.911 | reference |
| 8 levels | 97.99% / 17.3% | 1,338.79 | +48.6% | 4.009 | discarded |
| 16 levels | 99.42% / 54.3% | 716.41 | −20.5% | 3.830 | in the race; entropy 0.095 below the reference, at the edge of the guard |
| 12 levels, code corruption | 98.34% / 21.9% | 660.16 | −26.7% | 3.861 | in the race (best) |
| 12 levels, balanced sources | 97.86% / 30.8% | 1,052.17 | +16.8% | 3.969 | discarded |
| 12 levels, 38,400 steps (section 24) | 99.90% / 88.9% | 1,069.76 | +18.7% | 3.864 | worse than the 2,400-step one |

Tokenizer training speed: 853 pieces per second for the reference, 404 with code corruption (the decoder runs twice; 7.4 GiB against 5.5).

By tokenizer training steps (the 2,400-step tokenizer is a separate run; the others are one run):

| Tokenizer steps | Gen. PPL, generator on the mix | Gen. PPL, generator on TinyStories openings | Perfect stories | Codes in use L0 / L1 / L2 |
|---|---|---|---|---|
| 2,400 | 929.12 (two-seed mean 900.9) | 141.45 | 24% | 0.5% / 3.8% / 11.8% |
| 9,600 (snapshot) | 960.32 | 190.67 | 74% | 2.9% / 10.9% / 25.3% |
| 19,200 (snapshot) | 1,071.72 | 200.32 | 85% | 3.5% / 12.7% / 31.3% |
| 38,400 | 1,069.76 | 204.75 | 89% | 4.2% / 14.0% / 36.2% |

Hook to TinyStories, same generator budget: 141.45 against 106.54 for the TinyStories-only tokenizer of 2,400 steps (+32.8%); 204.75 against 91.46 at 38,400 steps (+123.9%); the official tokenizer gives 65.89. The BPE differs (+2.8% tokens per story).

Real text, 1,280 pieces per group (`results/evaluation/genppl_testo_vero_bpe8192.json`):

| Real text (BPE of the mix) | Gen. PPL: story openings | random pieces | Entropy: story openings | random pieces |
|---|---|---|---|---|
| Whole mix | 12.62 | 18.73 | 4.259 | 4.225 |
| TinyStories | 8.40 | 10.50 | 3.977 | 3.763 |
| SimpleStories | 14.68 | 16.11 | 4.200 | 4.012 |
| Cosmopedia stories | 15.13 | 22.51 | 4.450 | 4.351 |

The TinyStories check with the official BPE failed that day through an error in `common/data.py` (story openings required the source file of the mix; fixed). It was run on 27 November and returned 20 seconds before the first long generator started: **8.57** (entropy 3.955) against 9.67 in the paper, −11% (`results/evaluation/genppl_testo_vero_tinystories.json`).

- **Conclusion.** By the rules: 8 levels and balanced sources are discarded; code corruption and 16 levels stay in the race; the tokenizer of the mix does not do as well on TinyStories as a TinyStories tokenizer; the text gets worse from the snapshot at 9,600 steps on (clearly on TinyStories openings; on the mix the 9,600-step snapshot is within noise, +3.4%, and the 19,200-step one is 11.6% above it) and then flattens, together with the filling of levels 0-2, so by the rule the longer-trained tokenizer was to be dropped. **None of these verdicts should be trusted beyond "8 levels is clearly worst", which agrees with section 10.** The generators are about 48 times above real mixed text (900 against 18.73; on TinyStories the same budget was about 8 times above real text with the official tokenizer and 11 to 12 times with the TinyStories tokenizers of v0.1): they write text close to random words, and their validation loss is still falling fast when they stop. Such a generator rewards codes that are easy to learn, which favours barely trained tokenizers and decoders that tolerate wrong codes; both advantages can shrink or reverse with a trained generator. The confirmation at a medium budget planned by the rule was **not run**: code corruption, 16 levels and balanced sources are unconfirmed in either direction. Section 26 explains why the rule on the longer-trained tokenizer was not followed, and section 27 shows that tokenizer at 1.10× of the official one with a long generator.

  Deviation: the real-text check did not reproduce the paper's value. By the criterion above the real-text numbers of the mix were not to be used; they were kept, in two steps. On 24 November, with the official-BPE check failed, TinyStories openings with the BPE of the mix already gave 8.40 (−13%): the numbers of the mix were kept as "indicative until the check is redone" instead of being withdrawn, and 18.73 entered the reading rules of sections 26 and 27 with that label. On 27 November 8.57 came in one minute after the rules of section 27 had been written and 20 seconds before the mixed run started; about eight minutes after that start, and before any long-generator result, the reading was changed to "the same script on both sides": ratios to real text use 8.57 (TinyStories, official BPE), 8.40 (TinyStories, BPE of the mix) and 18.73 (mix), and the paper's 9.67 is quoted separately. The cause of the difference is not known; the script scores training stories truncated to 128 tokens, and the paper does not describe its "Data" row in enough detail to match it.

  Limits: one tokenizer per variant, one generator seed except the reference; all generators far from convergence; the verdict lines of the three cycle tables apply the automatic 5% screening rule against a reference trained on the mix, so their "MIGLIORA" lines for the rows trained on TinyStories openings (and for code corruption) are not findings.

## 26. Our tokenizer at the paper's exposure

*2026-11-24 to 2026-11-27 · new in v0.3*

- **Question.** Is a tokenizer trained on the mix with the exposure the paper reports for its tokenizer (122.88M training examples) a good base for a generator? It is the "ours" side of section 27.
- **Setup.** Budgets in proportion, worked out on 24 November from the data of section 25, with no new run: the mix has 13.5 times as many rows as TinyStories has stories (36.67M against 2.72M), so 51,200 pieces are 0.14% of it (1.9% on TinyStories); a 2,400-step tokenizer sees 1.7% of the mix, which corresponds to about 180 steps on TinyStories, and the 38,400-step one (27%) to the *short* TinyStories tokenizer (2,400 steps, 23%). By this proportion section 25 had compared barely trained tokenizers under a barely trained generator. The proportion is a rule of thumb, not a tested fact, and it was worked out after the snapshot results of section 25 were known (the paper's exposure had been chosen as the target of the long run earlier that day). **On that ground the rule of section 25 on the longer-trained tokenizer was not followed**; its second part, to understand the cause of the worsening, was not carried out either. 12 levels were kept, as in the official configuration; 16 levels, still in the race in section 25, were not tried at length. The medium-budget confirmation was replaced by one long tokenizer and long generators, as in the paper. Run `mytok-12std-dati-rv-mix_122880000_480000x256_s42`: the settings of section 24 for 480,000 steps × 256 = 122,880,000 pieces = 3.35 passes over the mix; lr 5e-4 → 5e-5 on one cosine curve; warm-up 1,920 steps as in section 24; no code corruption (as in the paper's TinyStories configuration, and because it halves the speed: about 85 hours instead of 39); snapshots at steps 38,400, 120,000, 240,000 and 360,000; validation every 24,000 steps on the interleaved validation set.
- **Decision rule.** Written before the run: reconstruction and code usage are recorded and compared with section 24, but do not decide; the judgement comes from the three long generators of section 27. Caveat written with it: if the bridge run is still far behind the official tokenizer, the weak point remains our tokenizer.
- **Results.**

| Step | Tokens correct | Perfect stories | Codes in use L0 / L1 / L2 | Mean over levels |
|---|---|---|---|---|
| 24,000 | 99.91% | 90.3% | 4.2% / 14.6% / 34.7% | 61.7% |
| 38,400 (snapshot) | 99.95% | 93.7% | 5.5% / 15.1% / 39.1% | 61.6% |
| 120,000 | 99.96% | 95.8% | 10.4% / 15.1% / 40.9% | 60.1% |
| 240,000 | 99.97% | 95.8% | 9.9% / 16.0% / 42.1% | 59.9% |
| 360,000 | 99.97% | 96.1% | 9.3% / 16.0% / 42.3% | 60.2% |
| 480,000 | 99.97% | **96.3%** | 9.1% / 15.7% / 43.2% | 60.4% |

Exported tokenizer loaded in the upstream code: identical codes; codes that change between batch sizes 256 and 16: 0.01%. Training time 39.3 hours (about 870 pieces per second, 5.5 GiB), spread over 62 hours: five pauses and one unplanned interruption shortly after the checkpoint at step 82,281, from which it resumed; all 2,400 logged steps are present once.

- **Conclusion.** Reconstruction rises until about step 120,000 and is almost flat afterwards (95.8% → 96.3% perfect stories): by this measure three quarters of the training change little. Level 0 uses about 9% of its codes (374 of 4,096 on the validation stories), level 1 16%, level 2 43%: far fewer than the official tokenizer on TinyStories (40% / 75% / 95% on its validation stories, sections 8 and 13). Whether the long training was worth its cost against, say, 120,000 steps cannot be told from reconstruction and was not tested with a generator. Limits: one tokenizer, one seed; the tokenizer's own validation loss wobbles around 0.0012-0.0014 after step 120,000; snapshots are not tokenizers trained for that long; the comparison with the official tokenizer's code usage is across different validation sets.

## 27. Three long generators: official, bridge, mixed

*2026-11-27 to 2026-11-30 · new in v0.3*

- **Question.** (1) How good is a generator trained for long on the mix on top of our tokenizer? (2) With the same tokenizer, how far is a generator trained only on TinyStories story openings from one on the official tokenizer, at equal stories and on the same kind of text? (3) How close does the generator recipe of this study come to the authors' full model with the official tokenizer and 13.5 times more stories than before?
- **Setup.** `configs/cicli/2026-11-27_v03-generatori-lunghi.yaml`. All three: standard 12-layer generator (88.6M), best recipe (constant corruption 0.5, FlexAttention, lr 1e-3 → 1e-4 on one cosine curve, warm-up 2,160 steps = 5%), 43,200 steps × 128 = 5,529,600 texts, seed 42, validation every 2,160 steps, a checkpoint every 5 minutes. Labels in the cycle table: NOI ("us") = mixed, PONTE = bridge, LORO ("them") = official.
  - **Mixed:** `gen-mytok12std-dati-rv-mix-480000x256_5529600_43200x128_c50_lr1e-3_flex_s42`, tokenizer of section 26, all pieces of the mix (15% of one pass).
  - **Bridge:** `…_flex_ts-inizi_s42`, same tokenizer, only the 2,717,494 pieces that open a TinyStories story (about 2 passes). Its logged validation loss is computed on the mixed validation set, not on TinyStories.
  - **Official:** `gen-tokuff_5529600_43200x128_c50_lr1e-3_flex_s42`, official tokenizer with pre-computed codes, TinyStories (about 2 passes).

  Order: mixed, bridge, official. The 409,600-story runs of section 14 are listed in the cycle only as references. Gen. PPL as always: 1,280 unconditional samples; the mixed generator's samples may start mid-story, like 73% of its training pieces. All three final evaluations ran without the memory cap described below.
- **Decision rule.** Written on 27 November 2026 about one minute before the cycle started, before any of the three runs had a result and before the real-text check of section 25 returned; the Mixed clause was changed nine and a half minutes later, as stated below, the others were not. One seed per run: only large differences count (the rule text named 5%; two seeds had differed by 1.3% at 409,600 stories). **Official:** references 25.88 (same recipe, 409,600 stories, two seeds), 16.58 (authors' full model, October release, my measurement), 9.67 (real text, paper); "close to the authors' model" if within 10% of 16.58. **Bridge against official:** ratio of the two Gen. PPL; references from v0.1: 1.39 (38,400-step tokenizer, 51,200-story generator) and 1.62 (2,400-step tokenizer, 409,600 stories); gap **closed** if the ratio is at most 1.05, **reduced** if below 1.39, **not reduced** otherwise; caveat written with the rule: the BPE changes too. **Mixed:** ratio to real mixed text (18.73) reported next to the official run's ratio to real TinyStories text from the same script; no threshold, it is the first point on the mix. As first written, this clause called the 18.73 "indicative until the TinyStories check confirms the script" and set the official run against the paper's 9.67; after the check had given 8.57 and the mixed run had started, it was changed to "the same script" (deviation, section 25). **Guard:** sample entropy not more than 0.1 below that of the corresponding real text. **Learning rate:** lr 1e-3 had never been tried beyond 3,200 steps; if the validation loss rises at two consecutive evaluations, or the run stops on a non-finite loss, the run is repeated with lr 3e-4 and the result reported as "recipe not suited to the long budget".
- **Results.**

| Run | Gen. PPL (five sampling seeds) | Entropy | Final validation loss | Real text, same script (entropy) | Ratio to real text | Training time |
|---|---|---|---|---|---|---|
| Official | **18.66** ± 0.15 (18.80 · 18.54 · 18.72 · 18.78 · 18.47) | 3.953 | 1.376 (TinyStories validation) | 8.57 (3.955) | 2.18 | 13.9 h |
| Bridge | **20.59** ± 0.38 (20.12 · 20.94 · 20.31 · 20.61 · 20.97) | 3.989 | 2.622 (mixed validation) | 8.40 (3.977) | 2.45 | 14.9 h |
| Mixed | 184.54 ± 16.17 (169.72 · 169.15 · 185.12 · 208.01 · 190.70) | 4.037 | 1.993 (mixed validation) | 18.73 (4.225) | 9.85 | 15.4 h |

Bridge / official = 20.59 / 18.66 = **1.10** (1.103). Official against 25.88: −27.9%; against 16.58: +12.5% (the 10% line is 18.24). Entropy against real text: official −0.002, bridge +0.012, mixed **−0.188**. Validation loss falls at each of the 20 evaluations in all three runs. Peak memory 5.8 GiB in training and 7.0 GiB in validation. Distinct level-0 codes among 65,536 training sequences: 2,558 (official), 456 (bridge), 608 (mixed).

Additional measurements, evaluation only (`evaluation/analisi_v03.py`, `evaluation/statistiche_campioni.py`; outputs in `results/evaluation/`).

Tokenizer floor: 1,280 real validation story openings encoded and decoded with no generator, scored like generated samples; accuracy on non-padding tokens.

| Tokenizer | Text | Gen. PPL, reconstructed | Gen. PPL, real text (another sample) | Tokens correct | Stories perfect |
|---|---|---|---|---|---|
| Ours, mixed data, 480,000 steps | TinyStories | 8.45 | 8.40 | 99.984% | 98.0% |
| Ours | SimpleStories | 14.72 | 14.68 | 99.978% | 97.3% |
| Ours | Cosmopedia stories | 15.23 | 15.13 | 99.946% | 93.4% |
| Official | TinyStories | 8.54 | 8.57 | 99.975% | 97.3% |

Validation loss per source, 2,048 story openings each; mixed and bridge share one code space, the official run has another:

| Generator | TinyStories | SimpleStories | Cosmopedia stories |
|---|---|---|---|
| Mixed | 1.729 | 1.946 | 2.296 |
| Bridge | 1.387 | 2.531 | 3.931 |
| Official (its own codes) | 1.375 | — | — |

Per level on TinyStories openings, official / bridge, in nats: L1 6.48 / 4.68 · L2 4.99 / 4.71 · L3 3.54 / 3.67 · L4 2.50 / 2.73 · L5 1.69 / 1.82 · L6 1.25 / 1.22 · L7 0.47 / 0.58 · L8-L10 within 0.06 · L11 0.28 / 0.36.

Samples (1,280 per run):

| Run | End before position 128 | Mean length in tokens | Entropy, all / full-length samples | Doubled words |
|---|---|---|---|---|
| Official, 5.53M | 6.7% | 127.2 | 3.953 / 3.965 | 1.0% |
| Bridge, 5.53M | 3.0% | 127.6 | 3.989 / 3.993 | 1.0% |
| Mixed, 5.53M | 36.8% | 103.3 | 4.037 / 4.316 | 2.1% |
| Official, 409,600 stories (section 14, seed 42 / 43) | 6.0% / 5.0% | 127.1 / 127.2 | 3.952 / 3.946 (all) | 2.0% / 1.9% |

- **Conclusion.** By the rules written before the runs:
  1. **Bridge against official: the gap is reduced, not shown closed** (1.10 is below 1.39 and above 1.05). With one seed per run 1.10 is clearly different from 1.39 and 1.62 and cannot be told from 1.05: 1.103 is 5.0% above 1.05, at the 5% named in the rule and inside the 6.7% single-run threshold. Which change lowered the ratio is not identified: against v0.1 the tokenizer saw 12.5 times more pieces, of mixed data (counted in TinyStories story openings about 9.1M, 3.35 passes, close to the 9.83M and 3.6 passes of the 38,400-step tokenizer), and the generators were trained 13.5 to 108 times longer. No TinyStories-only tokenizer was paired with a 5.53M-text generator; in v0.1 the ratio did not move between 51,200 and 409,600 stories (1.63 and 1.62, section 14).
  2. **Official tokenizer:** the recipe of this study reaches 18.66 at 5.53M stories, not "close" to the authors' full model by the 10% rule: +12.5%, that is 2.3% above the 18.24 line, a distance smaller than the single-run threshold. The learning-rate clause did not trigger in any run; whether a lower learning rate would do better at this budget was not tested.
  3. **Mixed:** 9.85 times real mixed text, with the entropy guard **not met**; a likely cause, looked for after the result, is that 37% of its samples end early (the full-length ones have entropy 4.32; about 23% of the real pieces are also shorter than 128 tokens, and real text of matching length was not measured), so its Gen. PPL should not be read as a clean quality figure. It saw 15% of one pass, its validation loss was still falling, and its loss is lower on TinyStories openings (1.73) than on Cosmopedia ones (2.30), sources that also differ in difficulty (real openings score 8.40 against 15.13). It is the weak point of v0.3.
  4. **Reconstruction of real text is not the bottleneck** for either tokenizer: real text decoded from its own codes scores like real text. The remaining distance lies in the codes a generator produces and in how the decoder handles them; how robust each decoder is to imperfect codes was not measured. This also rules out one guess about the paper's 9.67 (that it scored reconstructed text): reconstructed text scores 8.54.
  5. Training only on TinyStories openings is worth 0.34 nats on TinyStories against the mixed generator on the same tokenizer (1.387 against 1.729); the mixed run saw about 410,000 TinyStories openings, the bridge run 5.53M.
  6. The per-level losses of bridge and official are only indicative (different code spaces): our level 1 is much easier to predict, consistent with few codes in use, and the difference builds up at levels 3-5, 7 and at the last level.

  Limits and caveats; (b) to (e) were written down in a re-check of the method on 29 November, after the mixed run and before the other two were finished (the BPE caveat of (b) was already in the rule).
  (a) One training seed per run and one tokenizer. The 6.7% single-run threshold of this study comes from seed noise at 51,200 stories; at 409,600 stories two seeds differed by 1.3%; no pair exists at 5.53M. The rule named 5%, before the data; reading the result with the 6.7% threshold instead was decided in the re-check of 29 November, after the mixed result. The conclusion is the same with either: 1.103 is 5.0% above 1.05.
  (b) The bridge does not change "only the tokenizer": also the data the tokenizer was trained on (15% of its pieces are TinyStories), its BPE (2.8% more tokens per story, so 128 tokens hold slightly less text), the method that trained it, and 206 stories removed in cleaning, so the two generators see a different set and order of stories (the rule "same data order" above does not hold here). The official run uses pre-computed codes, the bridge run computes them during training.
  (c) The thresholds 1.05 and 1.39 come from other budgets and from tokenizers trained on TinyStories only; "closed" at 1.05 is not decidable with one seed.
  (d) The reading of the real-text check was changed after its value was known, about eight minutes after the mixed run had started and before any long-run result (section 25). The ratios to real text depend on it; the bridge/official ratio does not.
  (e) The bridge run's logged validation loss (2.622) is on the mixed validation set, two thirds outside its training data.
  (f) In the floor table the reconstructed text comes from validation stories and the real-text reference from training stories: differences of 0.1 are within sampling spread. Section 12 reports 93.3% perfect stories for the official tokenizer counting padded positions; the 97.3% here ignores them.
  (g) Execution history. Mixed run: unplanned shutdown at step 1,350 (resumed from the checkpoint at 1,257); crash of the training process (segmentation fault) nine seconds after the checkpoint at step 6,235; pause at step 14,584; on resuming, a second process was started by mistake at the same moment, and another one about four and a half hours later, mid-run: both stopped with an out-of-memory error without taking a step; second crash at step 38,800, inside the NVIDIA driver library (resumed from 38,725). From step 1,257 to 38,725 a cap of 7.5 GB on the GPU memory of the process was active (`common/gpu.py`, added because the GPU was shared with other work), and the in-training validation used batch 16 instead of 64; the cap was the main suspect for the two crashes and was removed for the last 4,475 steps and for the other runs, which had no crash of the training process. The cause was not established: the two changes of 27 November (the cap, and other programs on the GPU) coincide. Bridge run: one pause (step 13,763); on resuming, a second process was again started by mistake at the same moment and stopped with an out-of-memory error without taking a step (the guard added on 28 November ran only after the model had been built; it was moved to the start of the script on 29 November). Official run: one pause (step 15,964); the computer froze after step 39,150 (cause unknown) and the run resumed from the checkpoint at 39,069. `scripts/controlla_log.py` finds none of the 864 logged steps missing in each final trajectory, with the learning rate on the cosine curve; the only repeated steps are those between a checkpoint and an interruption, which were recomputed. Training runs in non-deterministic mode: a resumed run is not bit-identical to an uninterrupted one. After the double starts, a start of a run that is already training stops at once when the run is launched by its name, as the cycle runner does (on Linux only; a command with `--run auto` is not caught), and the cycle runner restarts a crashed training from its last checkpoint.
  (h) "Official tokenizer" = the authors' October 2026 release. The v0.1 references (409,600 stories here; 106.54, 91.46 and 65.89 in section 25) were trained on Windows 10, the v0.3 runs on Linux. 5.53M texts are 18.5 times fewer than the paper's generator budget.

  Not run: a second seed of the bridge and official runs (about 28 hours), which would fix the 1.10; a 5.53M-text generator on a TinyStories-only tokenizer of v0.1, which would separate the generator budget from the tokenizer's data and training length; a 51,200- or 409,600-text bridge generator on the 480,000-step tokenizer, which would show whether short tests mislead for one and the same tokenizer; a generator on the 120,000-step snapshot; a longer mixed run.

## Tooling added in v0.2, not yet used in an experiment

- **Warmup-stable-decay schedule** (`train.schedule=wsd`, `train.decay_steps`; `common/trainer.py`): linear warm-up, constant learning rate, then a linear decay to `min_lr` over the last `decay_steps`. The cosine schedule is unchanged and stays the default.
- **Extending a run** (`generator/train_generator.py --run <name> --estendi <new total steps>`): only for runs with `schedule=wsd` and no decay.
- **Descent branch** (`scripts/discesa.py`): copies the last checkpoint of a WSD run into a new run, decays the learning rate over D steps, exports and measures Gen. PPL, leaving the main run untouched. **Checkpoint evaluation** (`scripts/valuta_checkpoint.py`): exports and evaluates a paused run's checkpoint.
- Checked without GPU training: the learning-rate values of both schedules; the creation of a descent branch on a dummy run; a CPU export of the step-400 checkpoint of the grown run of section 20, which gives the same weights as its original export. A real extension and a complete descent branch have not been run on the GPU. No reported result uses these tools; this is still the case in v0.3, whose long runs use the cosine schedule.
