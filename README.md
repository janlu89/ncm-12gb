# Training a Next-Concept Model on a single 12 GB GPU

**Gianluca Meola** · Research note v0.3 · 2 December 2026 (v0.2: 23 November 2026; v0.1: 20 November 2026 UTC)  
[Read the paper (PDF)](paper/ncm-12gb.pdf) · [Experiments](EXPERIMENTS.md) · [Reproduce the results](REPRODUCING.md) · [Contact](mailto:gianluca.meola89@gmail.com)  
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24408540.svg)](https://doi.org/10.5281/zenodo.24408540) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-janlu89%2Fncm--12gb-yellow)](https://huggingface.co/janlu89/ncm-12gb)

> **Latest update — v0.3 · 2 December 2026**
>
> - **New:** a tokenizer trained here with the paper's exposure (480,000 steps, 122.88M pieces) on a mixed dataset of TinyStories, SimpleStories and Cosmopedia stories (36.67M pieces of at most 128 tokens), and three long generators with one recipe (5,529,600 texts each, seed 42). On TinyStories-style text the generator on our tokenizer scores **20.59** against **18.66** on the official tokenizer: a ratio of **1.10×**, where v0.1 measured 1.39–1.62× with TinyStories-only tokenizers at shorter budgets. → [Section 5](#5-a-mixed-dataset-a-tokenizer-at-the-papers-exposure-three-long-generators--new-in-v03)
> - **Not shown:** that the gap is closed, or which change lowered the ratio. Each long run has one training seed and there is one tokenizer. The rule written before the runs named a 5% margin for single-seed differences, and 1.103 is 5.0% above the 1.05 that the rule called "closed": right at that line, and inside the study's 6.7% single-run threshold. So 1.10 is clearly below 1.39, but cannot be told from 1.05. Between the two runs the tokenizer's training data, its BPE vocabulary and its exposure to TinyStories change together with the tokenizer, and no TinyStories-only tokenizer was paired with a generator of this length, so the effect of the longer generator alone is unknown.
> - **Also measured:** the same recipe on the official tokenizer reaches 18.66 at 5.53M texts, 12.5% above the authors' full released model in this evaluation (16.58). The generator trained on the mix itself is weak: 184.54, 9.85 times real mixed text, with the entropy guard not met, after seeing 15% of one pass over the mix.
> - **Negative:** short tests did not predict the long result on the mixed data. With generators of 51,200 pieces (0.14% of the mix) the mixed-data tokenizers scored 2.1–3.1× the official one on TinyStories openings, and looked worse when trained for more than 2,400 steps; with a generator of 5.53M texts the 480,000-step tokenizer is at 1.10×. No tokenizer was evaluated at both budgets, so whether the short-budget ranking reverses was not tested. Code corruption in tokenizer training (−27%) and 16 levels (−20%) looked better and balanced sources worse (+17%) in those short tests; none of the three was confirmed at a meaningful budget. Code corruption halves tokenizer training speed.
> - **Deviations, disclosed:** real TinyStories text scores 8.57 with the script written here, against 9.67 in the paper (unexplained). The check written beforehand said that in this case the real-text numbers of the mix should not be used. They were kept: first as "indicative" (24 November, after a first value of 8.40), then by changing the reading to "the same script on both sides" about eight minutes after the first long run had started, before any long-run result existed. A second rule, which said to drop the longer-trained tokenizer after the short tests, was not followed either. → [Section 5](#5-a-mixed-dataset-a-tokenizer-at-the-papers-exposure-three-long-generators--new-in-v03)
> - **Unchanged:** every v0.1 and v0.2 result and conclusion below; the 1.39× of v0.1 stands for the tokenizer and budget it was measured on. Full list of changes: [CHANGELOG.md](CHANGELOG.md).

> **Which official checkpoint.** In this study, "official tokenizer" and "official generator" always mean the authors' TinyStories release of 14–16 October 2026 (`hazyresearch/ncm-checkpoints`, revision `d342ce8aaea58830eef3b8ad473664673e41f692`; v0.1, v0.2 and v0.3 alike). On 23 November 2026 the authors replaced these files with a new release; it was not evaluated here, and no further release followed up to 30 November 2026. See [REPRODUCING.md](REPRODUCING.md) for the pinned revision and file hashes.

**Version history**

| Version | Date | What's new | Conclusions changed? | DOI |
|:---|:---|:---|:---|:---|
| **v0.3** | 2 Dec 2026 | Mixed dataset (TinyStories + SimpleStories + Cosmopedia stories) and its BPE; our tokenizer at the paper's exposure; three generators at 5.53M texts; short tests did not predict the long result on the mix | No; the 1.39× gap of v0.1 is qualified: 1.10× with the longer-trained mixed-data tokenizer and a long generator (reduced, not shown closed) | Assigned by Zenodo on release · all versions: [10.5281/zenodo.24408540](https://doi.org/10.5281/zenodo.24408540) |
| [v0.2](https://github.com/janlu89/ncm-12gb/tree/v0.2) | 23 Nov 2026 | Looped generator grown in depth; two negative tokenizer tests; WSD and descent-branch tooling (not yet used) | No; one finding added | [10.5281/zenodo.24478988](https://doi.org/10.5281/zenodo.24478988) |
| [v0.1](https://github.com/janlu89/ncm-12gb/tree/v0.1) | 20 Nov 2026 (UTC), archived on Zenodo 21 Nov | Initial release: data-initialised codebooks, retuned short-budget recipe, remaining 1.39× tokenizer gap | — | [10.5281/zenodo.24408541](https://doi.org/10.5281/zenodo.24408541) |

**How far can a Next-Concept Model get on one consumer GPU?** This study trains the tokenizer and generator on TinyStories, tests practical choices at small budgets, and documents the remaining gap to the authors' released tokenizer. The main result is a reproducible account of what helps, with the unsuccessful interventions and raw runs included. Version 0.2 adds a looped generator that can be grown in depth during training, and two more tokenizer interventions that did not help. Version 0.3 adds a mixed dataset with 3.6 times the stories of TinyStories, a tokenizer trained on it with the paper's exposure, and three generators trained 13.5 times longer than before.

| Finding | Measured change | Scope |
|:---|:---|:---|
| Initialise codebooks from data | **48% lower Gen. PPL** | 222.78 → 115.38; two generator seeds, one tokenizer per configuration |
| Retune the short-budget generator | **56% lower Gen. PPL** | 150.67 → 66.26; two generator seeds, official tokenizer |
| Train our tokenizer longer | **A 1.39× gap remains** (at the v0.1 budgets; see the v0.3 row) | 92.35 versus 66.26; two tokenizer seeds at the longest budget |
| *New in v0.2* · Grow a looped generator in depth during training | **No measurable loss of quality, equal or lower compute** (applied layers averaged over steps) | 24.52 and 24.17 versus 25.10 for 16 applied layers from scratch; ties under the 4.7% two-seed rule fixed before the second-seed runs; two seeds, official tokenizer, 409,600 stories |
| *New in v0.3* · Train our tokenizer with the paper's exposure on mixed data, and the generator 13.5 times longer | **Gap to the official tokenizer 1.10×**: reduced, not shown closed | 20.59 versus 18.66; one seed per run, one tokenizer; tokenizer data, BPE and exposure change together; 5,529,600 texts |

The first three comparisons use a generator trained on **51,200 stories**; the third uses different seed types on each side. The growth comparison uses **409,600 stories**, the v0.3 comparison **5,529,600**. Details below. Gen. PPL is generative perplexity under GPT-2 large, **lower is better**. These percentages describe this metric, not equivalent percentage gains in general text quality.

### Best generator so far · *New in v0.2*

Records of **this study**, on the official tokenizer with the improved recipe (constant corruption 0.5, FlexAttention, lr 1e-3), at a fixed budget of **409,600 stories** (3,200 steps × 128). Each value is the mean of two training seeds. These are not the authors' full-budget model: the paper reports 15.41 after about 102.4M stories, and their October 2026 release scores 16.58 in this evaluation.

| # | Gen. PPL | Change | Date | Runs |
|---:|---:|:---|:---|:---|
| 1 | 25.88 | 12-layer standard generator (v0.1) | 20 Nov 2026 | `gen-tokuff_409600_3200x128_c50_lr1e-3_flex_s42`, `_s43` |
| 2 | 25.10 | Looped generator, 16 applied layers, trained from scratch (−3.0%; more compute than #1) | 23 Nov 2026 | `…_flex_cicli4-4x2-4_s42`, `_s43` |
| 3 | 24.52 | Grown 12 → 16 applied layers at step 1,600 (−2.3% vs #2, with 12.5% fewer applied layers) | 23 Nov 2026 | `…_flex_cicli4-4x2-4-cresce1600_s42`, `_s43` |
| 4 | **24.17** | Grown 12 → 16 → 20 at steps 1,067 and 2,133, ending at 20 applied layers (−1.4% vs #3; same average number of applied layers as #2) | 23 Nov 2026 | `…_flex_cicli4-4x3-4-cresce1067-2133_s42`, `_s43` |

Consecutive records differ by less than the study's 4.7% threshold for two-seed means; #3 and #4 against #1 (−5.3% and −6.6%) exceed it, both with more compute (14 and 16 applied layers on average against 12). Run names abbreviated with `…` start with `gen-tokuff_409600_3200x128_c50_lr1e-3`. At the 51,200-story budget the best two-seed mean is 66.26 for the standard generator (v0.1) and 64.58 for the generator grown 12 → 16 (v0.2, seeds 60.91 and 68.25: a tie).

**Longer budget · *New in v0.3*.** At **5,529,600 texts** (43,200 steps × 128; 13.5 times the budget above; a text is a story or a piece of a story of at most 128 tokens) the standard 12-layer generator with the same recipe gives the lowest Gen. PPL of this study so far. This is a separate budget with **one training seed per run**; no looped or grown generator was trained at it, so these rows do not extend the ranking above.

| Gen. PPL | Generator and tokenizer | Date | Run |
|---:|:---|:---|:---|
| **18.66** | 12-layer standard generator on the official tokenizer, TinyStories (−27.9% against record #1 at 409,600 stories; 12.5% above the authors' full model, 16.58) | 30 Nov 2026 | `gen-tokuff_5529600_43200x128_c50_lr1e-3_flex_s42` |
| 20.59 | The same generator on a tokenizer trained here (mixed data, 480,000 steps), trained on the TinyStories story openings of the mix: the best result of this study without the official tokenizer (42.00 at 409,600 stories in v0.1, with the 2,400-step TinyStories tokenizer) | 29 Nov 2026 | `gen-mytok12std-dati-rv-mix-480000x256_5529600_43200x128_c50_lr1e-3_flex_ts-inizi_s42` |

> **Scope:** a study of training at small budgets on an RTX 3080 Ti (12 GB), not a full reproduction of the NCM paper. In v0.1 and v0.2 the maximum training exposure is 9.83M stories for our tokenizer and 0.41M for our generator, versus 122.88M and 102.4M reported in the paper (the training budget of the October 2026 release is not stated separately). *New in v0.3:* one tokenizer is trained on 122.88M pieces of the mixed dataset (the paper's count of training examples, on different data: 3.35 passes over 36.67M pieces) and three generators on 5.53M texts, still 18.5 times fewer than the paper's 102.4M. Stories seen are a data-exposure measure, not unique examples or a matched compute budget.

## What is an NCM?

[Next-Concept Models](https://arxiv.org/abs/2610.14162) generate text from coarse to fine. A VQ-VAE tokenizer compresses a story into a hierarchy of discrete codes. A separate generator learns to predict that hierarchy level by level, and the tokenizer's decoder turns the codes back into text.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/coarse_to_fine_dark.gif">
    <img src="figures/coarse_to_fine_light.gif" width="100%" alt="A held-out story reconstructed from increasing numbers of code levels, comparing the official tokenizer with one trained here. With level 0 alone the official tokenizer gives scattered fragments, while the tokenizer trained here gives a generic story opening; with all 12 levels both reproduce the story.">
  </picture>
</p>

The animation shows the hierarchy at work: one held-out story decoded from its first level only, then from more and more levels, with the official tokenizer and with the 38,400-step tokenizer trained here. It is **reconstruction of an encoded story**, not unconditional generation, and one example does not establish population-level quality.

For the released 12-level, 128-token configuration, level 0 is sampled from its empirical frequency and the generator predicts the remaining levels in **11 passes** (the paper's Table 8 counts 12 function evaluations for NCM on TinyStories). This pass count does not establish an equivalent wall-clock speedup over autoregressive generation. This study focuses on training and generated-text quality.

The authors released architecture code and checkpoints. The authors have not released training code ([issue #10](https://github.com/HazyResearch/ncm/issues/10) still open on 30 November 2026), so the training recipe here is a reconstruction with documented choices.

## 1. The largest tokenizer gain comes from data initialisation

![Tokenizer progression: Gen. PPL decreases from 222.78 with random codebooks to 115.38 with data initialisation, 108.17 with early restart, and 92.35 after longer tokenizer training. The official tokenizer gives 66.26.](paper/figures/tokenizer_progress.png)

With the generator recipe and budget fixed, initialising codebooks from data using k-means reduces Gen. PPL from **222.78 to 115.38 (−48.2%)**. Restarting dead codes only during the first 1,200 tokenizer steps reduces it further to **108.17 (−6.2%)**. Both comparisons average two generator seeds, but each tokenizer was trained only once.

The resulting recipe is called **R12** in this repository. Extending tokenizer training from 4,800 to 38,400 steps gives **103.61 → 92.35 (−10.9%)**. The longer setting has two tokenizer seeds, scoring 91.46 and 93.23 with the same generator training seed. The 4,800-step comparison has one tokenizer and one generator seed. The official tokenizer scores 66.26, averaged over two generator seeds: the remaining ratio is **1.39×**.

*New in v0.3:* this ratio belongs to a tokenizer trained on 9.83M TinyStories stories and judged with a 51,200-story generator. With a tokenizer trained on 12.5 times more pieces, of mixed data (its exposure to TinyStories story openings, about 9.1M, is close to those 9.83M), and generators trained 108 times longer than the 51,200-story ones, [section 5](#5-a-mixed-dataset-a-tokenizer-at-the-papers-exposure-three-long-generators--new-in-v03) measures 1.10×. Several things change at once there, so it qualifies the 1.39× without replacing it.

Snapshots of one long run score 95.15 at 9,600 steps and 90.27 at 19,200. They are checkpoints on one decaying learning-rate schedule, not independent shorter training runs or proof of a plateau.

Early-only code restarts are prior work, including [upstream PR #27](https://github.com/HazyResearch/ncm/pull/27); [issue #16](https://github.com/HazyResearch/ncm/issues/16) discusses restart behaviour and reconstruction versus generation. The contribution here is the measured downstream effect at these budgets, not the invention of that intervention.

## 2. A higher learning rate drives the generator recipe gain

![Generator recipe ablation on the official tokenizer: reconstructed paper recipe 150.67; constant corruption 137.82; with FlexAttention 133.11; with learning rate 0.001, 66.26.](paper/figures/generator_recipe.png)

On the frozen official tokenizer, at **400 steps × 128 stories**:

| Recipe | Gen. PPL | Change from baseline |
|:---|---:|---:|
| Reconstructed paper recipe: linear corruption 0.75 → 0.25, lr 3e-4 | 150.67 | — |
| Constant corruption 0.5 | 137.82 | −8.5% |
| + FlexAttention | 133.11 | −11.7% |
| + learning rate 1e-3 | **66.26** | **−56.0%** |

Each row averages two generator training seeds. Most of the gain arrives with the learning-rate change. The FlexAttention path also changes dropout behaviour relative to the baseline implementation, so its row is not an isolated test of an attention kernel's effect on quality.

At 102,400 stories, the complete recipe gives **74.82 → 43.84 (−41.4%)**, again with two seeds. This is evidence for the tested short budgets; its behaviour at full paper scale is unknown. Optimiser steps also matter: the reconstructed baseline reaches 83.16 when the same 51,200 stories are split into 800 steps × 64 rather than 400 × 128 (one seed).

## 3. More generator training improves both models, but leaves a gap

![Generator budget sweep: official tokenizer gives 66.26, 43.84 and 25.88; our 2,400-step tokenizer gives 108.17, 65.68 and 42.00. Ratios are 1.63, 1.50 and 1.62.](paper/figures/generator_budget.png)

This experiment freezes **our 2,400-step R12 tokenizer**. It does **not** test the best 38,400-step tokenizer above.

| Generator stories seen | Official tokenizer | Our R12, 2,400 steps | Ratio |
|---:|---:|---:|---:|
| 51,200 | 66.26 (2 seeds) | 108.17 (2 seeds) | 1.63× |
| 102,400 | 43.84 (2 seeds) | 65.68 (1 seed) | 1.50× |
| 409,600 | **25.88 (2 seeds)** | **42.00 (2 seeds)** | **1.62×** |

An eightfold increase in generator exposure lowers perplexity substantially on both frozen tokenizers, while the relative gap persists. This does not rule out other generator recipes or longer training. The corresponding sweep on the 38,400-step tokenizer remains open.

The authors' complete released model (October 2026 release) scores **16.58** in this evaluation; the paper reports **15.41**, a 7.6% difference not explained here. On 23 November 2026 the authors replaced that checkpoint: the commit message of a first replacement (`64de807f`, a 15,000-step EMA generator) reports 15.40; it was superseded the same day by the current files (`171e156f`, a 30,000-step EMA generator), whose commit message gives no score. Neither was measured here. The paper also reports 9.67 for real text and 8.89 for its autoregressive baseline; those two values were not remeasured here.

*New in v0.3:* real TinyStories text was measured with a script written for this study and scores 8.57, not 9.67; the difference is not explained (section 5). The autoregressive baseline is still not remeasured.

## 4. A looped generator can be grown in depth · *New in v0.2*

![Looped generator at 409,600 stories, official tokenizer, means of two seeds: 12 layers standard 25.88; 16 applied layers from scratch 25.10; grown from 12 to 16 applied layers 24.52; grown from 12 to 16 to 20 applied layers 24.17.](paper/figures/looped_growth.png)

The generator here is **looped**: 4 layers, then a block of 4 layers applied R times with the same weights, then 4 layers. R = 2 gives 16 applied layers with the parameters of a 12-layer model (88.6M). **Growth** means training with only the first repetition active (12 applied layers) and switching on further repetitions at fixed steps. A repetition switched on later starts as an exact copy of the trained block, because its weights are tied to it. One cosine learning-rate curve covers the whole run, with no restart at the switch.

On the official tokenizer with the improved recipe, at **409,600 stories (3,200 steps × 128)**:

| Generator | Applied layers on average | Seed 42 | Seed 43 | Mean | vs 16 from scratch |
|:---|---:|---:|---:|---:|---:|
| 12 layers, standard | 12 | 26.04 | 25.71 | 25.88 | +3.1% |
| 16 applied layers from scratch | 16 | 25.20 | 25.00 | 25.10 | — |
| Grown 12 → 16 at step 1,600 | 14 | 24.78 | 24.25 | 24.52 | −2.3% |
| Grown 12 → 16 → 20 at steps 1,067 and 2,133 | 16 | 24.53 | 23.81 | **24.17** | −3.7% |

By the rule for two-seed means (4.7%), fixed before the second-seed runs but after the seed-42 results were known, **both grown generators tie with the 16-applied-layer generator trained from scratch, and neither is worse**. Growing 12 → 16 does this with 12.5% fewer applied layers; its measured training time was 3–13% lower in these runs (76.7 and 72.6 minutes against 78.8 and 83.5). Growing 12 → 16 → 20 ends at 20 applied layers and has no 20-layer counterpart trained from scratch at this budget. It is 6.6% below the standard 12-layer generator, but with more compute (16 applied layers on average against 12; 80.5 and 81.7 minutes against 61.5 and 61.2; 8.1 against 7.0 GiB peak memory). That comparison was added to the rule after seed 42 had already shown −5.2%. Compute is counted as applied layers averaged over the steps, not as measured FLOPs; training times are summed over the logged intervals, excluding pauses and repeated steps. Entropies range from 3.945 to 3.964.

**What this shows:** a looped NCM generator can be grown in depth during training without a measurable loss of quality (no difference beyond the 4.7% two-seed threshold), at equal or lower compute counted as applied layers. **What it does not show:** that growth improves quality. Both two-seed comparisons are ties; each single-seed comparison is within the 6.7% single-run threshold; all four favour growth, and the two seeds agree within 0.2–0.7 points. This is a consistent observation, not a significant one.

**Limitations and confounds.** (a) Upstream scales the initial weights of residual projections by the number of layers, and looped models are built with the full number of applied layers (16 or 20) even while only 12 are active. A grown model before its switch is therefore not identical to the standard 12-layer model, and grown 12 → 16 → 20 differs in initialisation from 16 from scratch. The cleanest comparison is grown 12 → 16 against 16 from scratch: identical initial weights, same seed, same system and code. (b) The 12-layer baselines were trained and evaluated on Windows 10 in v0.1; all looped runs on Linux. (c) Training seeds change initialisation and corruption and dropout noise, but the data order is the same in every run, and for each seed both grown runs share the same from-scratch reference: the four comparisons are not independent, and two seeds probably underestimate run-to-run variance. (d) The 4.7% and 6.7% thresholds come from the seed noise of standard generators at 51,200 stories and are reused at 409,600. (e) No 20-layer model was trained from scratch at 409,600 stories; at 51,200 stories (one seed) grown 12 → 16 → 20 scored 62.46 against 64.43. Unplanned shutdowns interrupted the grown 12 → 16 seed-42 run and the 16-from-scratch seed-43 run; both resumed from their last checkpoint (the grown run before its switch step), as did the v0.1 12-layer seed-42 run.

At 51,200 stories the picture is noisier. A first grown run scored 60.91 against 64.85 from scratch; its second seed scored 68.25, and the two-seed means tie (64.58 vs 65.55). A 4 + 2×2 + 4 generator, with 12 applied layers and 74.4M parameters (−16%), scored 64.18 against 65.89 for the standard model (one seed, a tie). Only one block size and one schedule of switch steps were tested, all on the official tokenizer (October 2026 release).

**Prior work.** Growing a looped transformer by increasing the number of loops during training is not new: [Chen et al. (2026)](https://arxiv.org/abs/2609.19107) note that looping "provides a mechanism for model growth, by increasing the number of loops during training", and [UpLoop](https://arxiv.org/abs/2610.41720) (Liang et al., 2026) grows depth by copying learned layers before looping a shared middle block. Growing a network by stacking trained layers goes back to [progressive stacking for BERT](https://proceedings.mlr.press/v97/gong19a.html) (Gong et al., 2019; see also [Du et al., 2024](https://arxiv.org/abs/2405.15319)). Shared-weight, looped transformers go back to the [Universal Transformer](https://arxiv.org/abs/1807.03819) (Dehghani et al., 2019); looping has also been applied to [masked diffusion language models](https://arxiv.org/abs/2605.26106) (Lee et al., 2026). The design here was inspired by NVIDIA's [Dory1.0-4B](https://arxiv.org/abs/2611.03998) (Fishman et al., 2026), a looped model of the Nemotron-Labs-Dory family. The contribution here is only the measurement on an NCM generator trained on a 12 GB GPU, not the technique.

## 5. A mixed dataset, a tokenizer at the paper's exposure, three long generators · *New in v0.3*

![Gen. PPL on TinyStories-style text. Real TinyStories text 8.57; the authors' full model 16.58. At 5,529,600 texts: official tokenizer 18.66, our mixed-data tokenizer (bridge run) 20.59, ratio 1.10. At 409,600 stories in v0.1: official tokenizer 25.88, our 2,400-step TinyStories tokenizer 42.00, ratio 1.62.](paper/figures/long_generators.png)

*This section is section 6 of the [PDF](paper/ncm-12gb.pdf) and sections 23–27 of [EXPERIMENTS.md](EXPERIMENTS.md).*

**The data.** [TinyStories](https://arxiv.org/abs/2305.07759), [SimpleStories](https://arxiv.org/abs/2504.09184) and the `stories` subset of [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia): 9,787,214 training stories (validation stories set aside) after removing empty texts and exact duplicates. A new byte-level BPE of 8,192 tokens, in the authors' format, was trained on an 11% sample; on 666 held-out stories per source its encoding is identical, token for token, to that of the upstream encoder. Every story is cut into pieces of at most 128 tokens: **36,671,644 pieces**, 13.5 times the number of TinyStories stories. Only 26.7% of the pieces open a story; the others start in the middle of one. Cosmopedia stories are longer and mostly written for a general audience (74% of them), so the mix is harder than TinyStories: random real pieces of the whole mix score 18.73, against 10.50 for those of its TinyStories part (story openings only: 12.62 against 8.40).

| Source | Stories | Tokens per story | Pieces | Share of pieces |
|:---|---:|---:|---:|---:|
| TinyStories | 2,717,494 | 205.2 | 5,599,532 | 15.3% |
| SimpleStories | 2,115,671 | 293.1 | 5,705,214 | 15.6% |
| Cosmopedia stories | 4,954,049 | 606.8 | 25,366,898 | 69.2% |

**The tokenizer.** The R12 recipe of section 1, without code corruption, for 480,000 steps × 256 = **122.88M pieces** (3.35 passes over the mix): the number of training examples the paper reports for its TinyStories tokenizer. On 4,096 held-out story openings (the three sources in turn) it reconstructs 99.97% of tokens and 96.3% of the stories perfectly; that figure is already 95.8% at step 120,000 and barely moves afterwards. The coarse levels stay sparsely used: 9% / 16% / 43% of the 4,096 codes at levels 0 / 1 / 2. Training took 39.3 hours.

**Three generators, one recipe.** Standard 12-layer generator (88.6M parameters), the improved recipe of section 2 (constant corruption 0.5, FlexAttention, lr 1e-3 on one cosine curve), **43,200 steps × 128 = 5,529,600 texts**, training seed 42:

| Run | Tokenizer | Generator training data | Gen. PPL | Entropy | Real text, same script | Ratio to real text |
|:---|:---|:---|---:|---:|---:|---:|
| Official | official (October 2026 release) | TinyStories, about 2 passes | **18.66** ± 0.15 | 3.953 | 8.57 | 2.18 |
| Bridge | ours: mixed data, 480,000 steps | only the TinyStories story openings of the mix, about 2 passes | **20.59** ± 0.38 | 3.989 | 8.40 | 2.45 |
| Mixed | ours: mixed data, 480,000 steps | the whole mix, 15% of one pass | 184.54 ± 16.17 | 4.037 | 18.73 | 9.85 |

± is the spread over the five sampling seeds of one model, not over training seeds. "Real text" is the Gen. PPL of 1,280 real training pieces of the matching kind (TinyStories openings with the official BPE and with the BPE of the mix; random pieces of the mix), computed like that of generated samples. The mixed run is scored on mixed-style text: its Gen. PPL is not comparable with the two TinyStories rows.

**Bridge against official: 20.59 / 18.66 = 1.10×.** The mixed run changes dataset and tokenizer together, so the bridge run puts a generator on our tokenizer back on TinyStories story openings, where its text can be scored against the official run's. The reading rule, fixed on 27 November 2026 before the runs: gap *closed* if the ratio is at most 1.05, *reduced* if it is below 1.39, *not reduced* otherwise. By that rule the gap is **reduced, not shown closed**. v0.1 measured 1.39× (38,400-step TinyStories tokenizer, 51,200-story generator) and 1.62× (2,400-step tokenizer, 409,600-story generator). Which change lowered the ratio is not identified: tokenizer data, tokenizer training length and generator budget all changed, and no TinyStories-only tokenizer was paired with a 5.53M-text generator (in v0.1 the ratio did not move between 51,200 and 409,600 stories: 1.63 and 1.62). Counted in TinyStories story openings seen, the mixed-data tokenizer (about 9.1M, 3.35 passes) is close to the 38,400-step tokenizer of v0.1 (9.83M, 3.6 passes); the factor 12.5 counts all pieces of the mix.

**Official tokenizer, long run.** 18.66 is 27.9% below the same recipe at 409,600 stories (25.88, two seeds) and 12.5% above the authors' full released model in this evaluation (16.58). The rule called a result within 10% of 16.58 (below 18.24) "close to the authors' model": not met, by 2.3%, a distance smaller than the study's single-run threshold. In all three runs the validation loss fell at each of the 20 evaluations: the lr 1e-3 recipe, never tried beyond 3,200 steps before, held for 43,200. Whether a lower learning rate would do better at this budget was not tested.

**The mixed-data generator is the weak point.** 184.54 is 9.85 times real mixed text, and its sample entropy (4.037) is 0.19 below that of real mixed text (4.225): the entropy guard of 0.1 is not met. 37% of its samples end before position 128 (3% for the bridge run, 7% for the official one) and the mean length is 103 tokens; its full-length samples have entropy 4.32. Early endings are a likely cause of the low entropy, not an established one: about 23% of the real pieces of the mix are also shorter than 128 tokens, and the entropy of real text of matching length was not measured. It saw 5.53M of 36.67M pieces, once, and its validation loss was still falling at the end. On story openings its validation loss is 1.73 for TinyStories, 1.95 for SimpleStories and 2.30 for Cosmopedia; the sources also differ in difficulty (real openings score 8.40, 14.68 and 15.13).

**Reconstruction of real text is not the bottleneck.** Real story openings encoded and decoded by a tokenizer, with no generator involved, score like real text: 8.45 with ours and 8.54 with the official one on TinyStories (real text: 8.40 and 8.57 on a different sample of stories), with 99.98% and 99.97% of the non-padding tokens correct. The distance between 18.66 or 20.59 and real text therefore lies in the codes a generator produces and in how the decoder handles them; how robust each decoder is to imperfect codes was not measured here. On TinyStories openings the bridge generator's validation loss is 1.387 and the official run's 1.375, but the two code spaces differ and such losses do not rank tokenizers (level 1 is much easier to predict with ours, 4.68 against 6.48 nats; levels 3–5, 7 and 11 are slightly harder).

**Short tests did not predict the long result.** Before the long runs, tokenizer variants were screened as in v0.1, with 2,400-step tokenizers and generators of 51,200 pieces. That is 0.14% of the mix (on TinyStories the same budget covered 1.9% of the stories), and the reference generator scores about 900, some 48 times real mixed text: text close to random words.

| Tokenizer on the mix (2,400 steps unless stated), generator of 51,200 pieces | Gen. PPL on the mix | Against the reference | On TinyStories openings |
|:---|---:|---:|---:|
| 12 levels: reference, two generator seeds | 929.12 / 872.75 | — | 141.45 |
| 8 levels | 1,338.79 | +48.6% | |
| 16 levels | 716.41 | −20.5% | |
| Code corruption during tokenizer training | 660.16 | −26.7% | |
| Balanced sources (one third each) | 1,052.17 | +16.8% | |
| 12 levels, 38,400 steps: snapshot at 9,600 / snapshot at 19,200 / final | 960.32 / 1,071.72 / 1,069.76 | +18.7% (final) | 190.67 / 200.32 / 204.75 |

One seed per row except the reference. In these tests the tokenizer trained for longer gave worse text: clearly on TinyStories openings (141.45 at 2,400 steps against 190.67 to 204.75), where the same generator budget gave 106.54 and 91.46 with the TinyStories-only tokenizers of v0.1 and 65.89 with the official one; on the mix from the 19,200-step snapshot on (the 9,600-step snapshot is within noise). The rule written before the snapshot test said that in this case the longer-trained tokenizer "as it is" should be dropped and the cause understood. **That rule was not followed**, and the reason was worked out after the snapshot results were known. It is a rule of thumb, not a tested fact: in proportion to the dataset a 2,400-step tokenizer on the mix (1.7% of one pass) corresponds to about 180 steps on TinyStories, so the screening may have compared barely trained tokenizers with a barely trained generator. The cause of the worsening was not investigated. The tokenizer was trained for 480,000 steps anyway, with 12 levels as in the official configuration (16 levels were not tried at length), and with a generator of 5.53M texts it is at 1.10× of the official one. No tokenizer was evaluated at both budgets: this shows that the short tests did not predict the long result, not that their ranking reverses. Of the screening results, only "8 levels is clearly worst" agrees with v0.1. Code corruption and 16 levels (better), and balanced sources (worse), were **not** re-tested at a meaningful budget and remain unconfirmed in either direction. Code corruption also halves tokenizer training speed (404 against 853 pieces per second): at the paper's exposure about 85 hours instead of 39.

**Limits.** (a) One training seed per long run and one tokenizer. The rule written before the runs named a 5% margin for single-seed differences; the study's single-run threshold is 6.7%, taken from seed noise at 51,200 stories; two seeds differed by 1.3% at 409,600 stories and no pair exists at 5.53M. 1.103 is 5.0% above 1.05, so 1.10 is clearly below 1.39 and 1.62 but cannot be told from 1.05. (b) Between the bridge and the official run more than the tokenizer changes: the data the tokenizer was trained on and the method that trained it, the BPE vocabulary (2.8% more tokens per TinyStories story, so 128 tokens hold slightly less text), the tokenizer's exposure to TinyStories (15% of its training pieces), and 206 fewer stories after cleaning, so the two generators also see the stories in a different order. The official run reads codes computed once before training, the bridge run encodes each batch during training. (c) The thresholds 1.05 and 1.39 were fixed before the runs but come from other budgets and from tokenizers trained on TinyStories only. (d) **Deviation.** The real-text reference measured with the script written here is 8.57 for TinyStories, against 9.67 in the paper (−11%, not explained; decoding through the tokenizer does not explain it: 8.54). The check written on 24 November said that if this value were far from 9.67 the real-text numbers of the mix should not be used. It failed twice. On 24 November the run with the official BPE stopped on an error and TinyStories openings with the BPE of the mix gave 8.40 (−13%): the real-text numbers of the mix were kept as "indicative" instead of being withdrawn. On 27 November the reading rules of the long runs were written about one minute before the check with the official BPE returned 8.57, and still set the official run against the paper's 9.67; about eight minutes after the first long run (the mixed one) had started, and before any long-run result existed, that clause was changed to "the same script on both sides" (8.57, 8.40 and 18.73). The ratios to real text above rest on that changed reading, the 1.10× does not. (e) The validation loss logged by the bridge run (2.622) is computed on the mixed validation set, two thirds of which is outside its training data; it is not a TinyStories loss. (f) Execution history. The mixed run was interrupted by an unplanned shutdown (step 1,350) and by two crashes of the training process (around steps 6,240 and 38,800; segmentation faults, the second inside the NVIDIA driver library) while a GPU memory cap of 7.5 GB was active (steps 1,257 to 38,725; in-training validation used batch 16 instead of 64 in that stretch); it was paused once, and twice a second process was started by mistake and stopped with an out-of-memory error without taking a step. The cap was removed for its last 4,475 steps and for the other two runs. The bridge run was paused once; when it was resumed, a second process was started by mistake at the same moment and stopped with an out-of-memory error without taking a step. The official run was paused once and resumed once after the computer froze. Every resume restarted from the last checkpoint, and a check of the logs (`scripts/controlla_log.py`) finds no missing step in the final trajectory (the only repeated steps are those between the last checkpoint and each interruption), with the learning rate on the planned curve. Training is non-deterministic, so a resumed run is not bit-identical to an uninterrupted one. (g) "Official tokenizer" is the authors' October 2026 release, as everywhere in this study. (h) 5.53M texts are still 18.5 times fewer than the paper's generator budget, and the v0.1 references (409,600 stories, and the 51,200-story values quoted for the short tests) were trained on Windows 10, the v0.3 runs on Linux.

**Prior work and credits.** Corrupting codes while training the tokenizer is not an idea of this study: it is an option of the authors' released LM1B tokenizer configurations (`config/eval/lm1b-small.yaml`, `-medium`, `-large`; their TinyStories configuration does not use it) and is implemented in [ja-ncm](https://github.com/ronantak/ja-ncm), a training implementation with Japanese models (commits signed by Ronan Takizawa), whose loss weight of 0.5 is used here. Data: TinyStories (Eldan and Li, 2023; CDLA-Sharing-1.0), [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories) (Finke et al., 2025, arXiv:2504.09184; MIT; synthetic text generated with gpt-4o-mini-2024-07-18) and [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) (Ben Allal et al., 2024; Apache-2.0; synthetic text generated with Mixtral-8x7B-Instruct-v0.1), licences as stated on their dataset cards on 30 November 2026.

## What the diagnostics suggest

**Better reconstruction does not reliably rank these tokenizers for generation.** Across ten evaluated tokenizers—eight training runs and two snapshots—mean code usage correlates more strongly with Gen. PPL (Spearman −0.90; −0.83 excluding the snapshots) than perfect-story reconstruction does (−0.48). This is a small, post-hoc comparison with exceptions, not a causal result or a replacement for training a generator.

**Level 0 behaves differently, but its role is unresolved.** Swapping its code changes 0.07% of decoded tokens in the official tokenizer, versus 4.0–5.5% in our R12 tokenizers trained at batch 256 for 4,800 steps or more (3.0% without level-0 normalisation). The animation above shows the same contrast on one story. Yet our batch-4,096 tokenizer also has an almost inert level 0 (0.05%) and still scores 100.36. An inert level 0 alone does not explain good generation.

*New in v0.2* · **Two more tokenizer interventions did not help (one seed each).** At batch 256 the fixed dead-code restart threshold (0.1) lies above the uniform usage share of a level-0 code (256 / 4,096 = 0.0625 per step), so while restart is active it is expected to replace all but the most used level-0 codes. Making the threshold relative to each level gave 114.90 against 106.54, and level 0 did not fill. Matching the official tokenizer's codebook memory with EMA decay 0.9968 gave 157.80. The 1.39× gap remains open (at these budgets; for v0.3 see section 5).

*New in v0.3* · **Sparse coarse levels did not prevent a ratio of 1.10×.** The mixed-data tokenizer of section 5 uses 9% / 16% / 43% of its codes at levels 0 / 1 / 2 on its validation stories, far fewer than the official tokenizer on TinyStories (40% / 75% / 95% on its validation stories; sections 8 and 13 of the experiment record) and fewer than the 38,400-step TinyStories tokenizer of section 1 (12% / 35% / 58%), yet it is the tokenizer trained here that comes closest to the official one. The comparison is not controlled (different data, training length and generator budget), so it does not show that coarse-level usage is irrelevant; it weakens it as the main suspect.

The tested batch sizes, removal of level-0 normalisation, and an fp32/fp64 encoding difference in the official tokenizer did not eliminate the gap. Several tests have one seed. They narrow the investigation without establishing equivalence or ruling out entire explanations. Similar cross-entropy losses on different tokenizers also do not imply equal prediction quality: their target code distributions differ. See the [experiment record](EXPERIMENTS.md) for setups, counterexamples and limitations.

## Evaluation and reproducibility

Each model is evaluated on **1,280 unconditional stories**: 256 for each of five sampling seeds, using temperature 1 and no top-k or top-p truncation. The authors' evaluation scripts score the text with GPT-2 large. Sample entropy is a guard against repetitive output, not a substitute for judging text quality.

Training seeds and sampling seeds answer different questions. Most tokenizers have only one training seed; paired generator runs change initialisation while keeping data order fixed. The `±` values in the raw run report describe variation across sampling seeds of one trained model, **not uncertainty across independent training runs**.

The 12-level models have 36.4M tokenizer parameters and 88.6M generator parameters. A 51,200-story generator run takes about 10–12 minutes and peaks at 7.0 GiB of PyTorch-allocated memory on the study hardware. A 409,600-story run takes about 62–70 minutes; the longest tokenizer training of v0.1 took about 3 h 15 min. *New in v0.2* · Uninterrupted looped generators at 409,600 stories took 74–84 minutes end to end (88 for a resumed run) and peaked at 7.0 GiB (16 applied layers) and 8.1 GiB (20). The v0.2 runs were trained on Linux (Ubuntu); v0.1 runs on Windows 10. *New in v0.3* · The 480,000-step tokenizer took 39.3 hours of training (about 870 pieces per second, 5.5 GiB), spread over 62 hours with pauses; each 5.53M-text generator took 13.9 to 15.4 hours (5.8 GiB while training, 7.0 GiB during validation); preparing the mixed dataset took under an hour of CPU after a 13.6 GB download. All v0.3 runs were trained on Linux. These are local measurements, not portable speed guarantees.

Start with [REPRODUCING.md](REPRODUCING.md) for the environment, dependencies, exact commands, evaluation protocol and pause/resume details.

| Resource | What it contains |
|:---|:---|
| [Paper (PDF)](paper/ncm-12gb.pdf) | The illustrated research note |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Questions, decision rules, results and conclusions for every experiment |
| [CHANGELOG.md](CHANGELOG.md) | *New in v0.2* · What changed in each version, and whether conclusions changed |
| [results/RUNS.md](results/RUNS.md) | 27 tokenizer runs, 108 evaluated generator runs, 5 interrupted or cancelled runs |
| [results/evaluation/](results/evaluation/) · [results/data_mix/](results/data_mix/) | *New in v0.3* · Real-text references, tokenizer floor, per-source losses and sample statistics; statistics and logs of the mixed dataset |
| [data/mix/](data/mix/) | *New in v0.3* · Scripts that build the mixed dataset, and the BPE vocabulary trained for it |
| [results/runs/](results/runs/) · [runs_index.csv](results/runs_index.csv) | Configurations, full logs, evaluation outputs and sample text |
| [configs/](configs/) · [tokenizer/](tokenizer/) · [generator/](generator/) | Experiment configurations and training code |
| [benchmarks/](benchmarks/) · [evaluation/](evaluation/) · [tests/](tests/) | Diagnostics, evaluation and technical checks |

## Checkpoints

The weights are on Hugging Face: **[huggingface.co/janlu89/ncm-12gb](https://huggingface.co/janlu89/ncm-12gb)** (about 4.6 GB, not included in this code repository). The folders there mirror `runs/` here, so downloading them into the root of this repository is enough to use them. The package contains fourteen checkpoints; the four of v0.1:

| Checkpoint | Intended use / measured result |
|:---|:---|
| R12 tokenizer, 38,400 steps, seed 42 | 91.46 with a separately trained 51,200-story generator |
| R12 tokenizer, 2,400 steps, seed 42 | Required tokenizer for the generator below |
| Generator on R12 **2,400-step** tokenizer, seed 42 | 409,600 stories; Gen. PPL **42.76** |
| Generator on the official tokenizer, seed 42 | 409,600 stories; Gen. PPL **26.04** |

*New in v0.2* · **Six new checkpoints added in v0.2** (356 MB each). They are the six looped generators behind the growth comparison, all trained on the official tokenizer for 409,600 stories, so that every number in section 4 can be checked. Each needs the official tokenizer (October 2026 release, see above) and its own `config.yaml` (the `cicli` section sets the number of layers). All have 88.6M parameters.

| Checkpoint | Seed 42 | Seed 43 |
|:---|---:|---:|
| 16 applied layers from scratch (4 + 4×2 + 4) | 25.20 | 25.00 |
| Grown 12 → 16 at step 1,600 | 24.78 | 24.25 |
| Grown 12 → 16 → 20 at steps 1,067 and 2,133 | 24.53 | 23.81 |

*New in v0.3* · **Four new checkpoints added in v0.3** (about 1.3 GB). They are the mixed-data tokenizer and the three long generators of section 5. The two generators on our tokenizer need that tokenizer and the BPE files in `data/mix/base/` of this repository; the third needs the official tokenizer (October 2026 release).

| Checkpoint | Size | Measured result |
|:---|---:|:---|
| Tokenizer on the mixed dataset, 480,000 steps × 256, seed 42 | 222 MB | 99.97% of tokens, 96.3% of stories reconstructed on mixed validation openings |
| Generator on it, trained on the TinyStories openings of the mix (bridge), 5,529,600 texts | 356 MB | Gen. PPL **20.59** on TinyStories-style text |
| Generator on it, trained on the whole mix, 5,529,600 texts | 356 MB | Gen. PPL 184.54 on mixed-style text; entropy guard not met |
| Generator on the official tokenizer, TinyStories, 5,529,600 texts | 356 MB | Gen. PPL **18.66** |

**The package does not include a generator trained on the 38,400-step tokenizer.** Tokenizers and generators must use the matching learned code space; substituting the longer-trained tokenizer is not a valid upgrade. The official tokenizer remains a separate upstream dependency.

## Citation, credit and contact

Meola, G. (2026). *Training a Next-Concept Model on a single 12 GB GPU* (v0.3, research note). Zenodo. https://doi.org/10.5281/zenodo.24408540

```bibtex
@misc{meola2026ncm12gb,
  author = {Meola, Gianluca},
  title  = {Training a Next-Concept Model on a single 12 GB GPU},
  year   = {2026},
  note   = {v0.3, work in progress},
  doi    = {10.5281/zenodo.24408540},
  url    = {https://github.com/janlu89/ncm-12gb}
}
```

The DOI above, [10.5281/zenodo.24408540](https://doi.org/10.5281/zenodo.24408540), always points to the latest version. The version-specific DOI of v0.3 is assigned by Zenodo on release; v0.2 is [10.5281/zenodo.24478988](https://doi.org/10.5281/zenodo.24478988) and v0.1 is [10.5281/zenodo.24408541](https://doi.org/10.5281/zenodo.24408541). [CITATION.cff](CITATION.cff) provides machine-readable citation metadata.

Built on [HazyResearch/ncm](https://github.com/HazyResearch/ncm) and the [NCM paper](https://arxiv.org/abs/2610.14162), with TinyStories data by Eldan and Li ([arXiv:2305.07759](https://arxiv.org/abs/2305.07759); licence CDLA-Sharing-1.0) as pre-tokenised by the NCM authors. *New in v0.3:* the mixed dataset also uses [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories) (Finke et al., 2025, [arXiv:2504.09184](https://arxiv.org/abs/2504.09184); MIT) and the `stories` subset of [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia) (Ben Allal et al., 2024; Apache-2.0); no dataset is redistributed here, see [data/mix/README.md](data/mix/README.md). Upstream attribution and its pinned revision are in [NOTICE](NOTICE) and [third_party/README.md](third_party/README.md). Code is released under [MIT](LICENSE); see the dataset cards for data terms.

For replication questions, technical feedback or collaboration: **[gianluca.meola89@gmail.com](mailto:gianluca.meola89@gmail.com)**.
