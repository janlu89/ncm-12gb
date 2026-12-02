# Third-party code

This project builds on the Next Concept Model (NCM) reference implementation:

- Repository: https://github.com/HazyResearch/ncm
- License: MIT, Copyright (c) 2025 hermann kumbong
- Commit used for every experiment in this repository: `c70274273f489abc73832b2b98584a8483b6b203`

The upstream code is **not** included here. Our scripts import it from `third_party/ncm/` and never modify it.

## Getting the upstream code

From the root of this repository:

```
git clone https://github.com/HazyResearch/ncm third_party/ncm && git -C third_party/ncm checkout c70274273f489abc73832b2b98584a8483b6b203
```

## Authors' files

Every run reads `artifacts/tinystories/config.yaml` and the BPE vocabulary and merges next to it, even when
training from scratch; runs on the official tokenizer and the reference measurements also need the official
checkpoints. All of them come from the authors' Hugging Face repository `hazyresearch/ncm-checkpoints`
(folder `tinystories`, MIT licence). They are not redistributed here, with one exception since v0.3:
`data/mix/base/config.yaml` is an unmodified copy of the authors' `tinystories/config.yaml` (the 2,483-byte file
listed below), used as the description of the architecture for tokenizers trained on the mixed dataset.

Every result in this repository uses the release of 14-16 October 2026, revision
`d342ce8aaea58830eef3b8ad473664673e41f692` (download with `--revision d342ce8aaea58830eef3b8ad473664673e41f692`).
The authors replaced `tokenizer.pt`, `generator.pt` and `config.yaml` on 23 November 2026, in three commits
(`64de807f`, `e34c3fab`, `171e156f`); none of the newer files was evaluated here, and `171e156f` was still the
latest commit on 30 November 2026. v0.3 uses the October
release like v0.1 and v0.2. SHA-256 of the files used:

| File | Bytes | SHA-256 |
|---|---|---|
| `tinystories/tokenizer.pt` | 221,861,835 | `76e26003719db32dc3d542518951c286be07d6a5881f29ad5152d299764b0f81` |
| `tinystories/generator.pt` | 356,160,651 | `0acaf4f795390f9f7ccc8f84047867619a1d00e291681e299b855d7e563be6ff` |
| `tinystories/config.yaml` | 2,483 | `4009baccad5a159bfc12cd48f3da17c22c4a281b86f71f2fc70b7c1bbb62004b` |

## Datasets of the mixed dataset (v0.3)

Not redistributed here; `scripts/scarica_dataset_mix.sh` downloads them. Licences as on the dataset cards on
30 November 2026.

| Dataset | Used | Licence |
|---|---|---|
| TinyStories (Eldan and Li, 2023, arXiv:2305.07759) | the authors' pre-tokenised files (`hazyresearch/ncm-datasets`, folder `tinystories`, revision `6580ba41a4b0a976dde876fbe84d25327617b0e6`, tagged MIT), decoded to text | CDLA-Sharing-1.0 (`roneneldan/TinyStories`) |
| SimpleStories (Finke et al., 2025, arXiv:2504.09184) | `SimpleStories/SimpleStories`, revision `e63b8adc3b1a1bdc7cac5b500d150b71346b0628` | MIT |
| Cosmopedia, subset `stories` (Ben Allal et al., 2024) | `HuggingFaceTB/cosmopedia`, revision `0ae6ec63f91742bd2d1eaef4f02232c55d719385` | Apache-2.0 |

## Related code

The option `tokenizer.corruzione_codici` (code corruption during tokenizer training) follows the `code_corruption`
option of the authors' LM1B tokenizer configurations (`config/eval/lm1b-small.yaml`, `-medium`, `-large` in the
upstream repository) and its implementation in ja-ncm (https://github.com/ronantak/ja-ncm, commits signed by Ronan
Takizawa; announced in upstream issue #10 as `ronantakizawa/ja-ncm`, an address that returned 404 on 30 November
2026). The loss weight of 0.5 for the corrupted branch is taken from ja-ncm. No code was copied from ja-ncm.
