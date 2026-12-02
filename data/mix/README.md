# Mixed dataset (new in v0.3)

TinyStories + SimpleStories + Cosmopedia stories, tokenised with a new byte-level BPE of 8,192 tokens and cut into
pieces of at most 128 tokens. The data themselves are not in this repository; the scripts here rebuild them. The full
ordered recipe, with the measured times, is in [REPRODUCING.md](../../REPRODUCING.md#v03-mixed-dataset-tokenizer-and-three-long-generators).

| File | What it does |
|---|---|
| `../../scripts/scarica_dataset_mix.sh` | step 2: downloads the SimpleStories and Cosmopedia `stories` parquet files into `data/raw/` |
| `prepara_testi.py` | step 3: one clean text per story, exact duplicates and empty texts removed, fixed validation split → `data/mix/testi/` |
| `allena_bpe.py` | step 4: trains the BPE in the authors' pickle format and checks it token for token against the upstream encoder → `data/mix/bpe/` |
| `tokenizza.py` | step 5: tokenises and cuts every story into pieces → `data/mix/bpe8192/` (Linux) |
| `valida_alternata.py` | step 6: rewrites the validation file with the three sources in turn |
| `base/` | base configuration for tokenizers trained on the mix, with the BPE used in the study |

Step numbers are those of REPRODUCING.md. Steps 3-6 need Python 3.12 with the packages in `environment/requirements-data.txt` (a separate environment from the
training one); `allena_bpe.py` also imports the upstream encoder from `third_party/ncm/` to check the result.

## `base/`

| File | Bytes | SHA-256 |
|---|---:|---|
| `bpe_vocab_8192.pickle` | 97,657 | `29387da70e1de45a0b56084491eaa1d7c4c06015bbc59c3b6be08fb769c14ebb` |
| `bpe_merges_8192.pickle` | 107,564 | `57ad415b290c5c00e7db9b22b80c1bb686d1815fb8e44b905837034f2f429575` |
| `tokenizers.json` | 557,798 | `990f123b8f5bb68cb52fb81996b61b0f3664bc3897cc50b5ca4e5e67ad0ab3ef` |
| `config.yaml` | 2,483 | `4009baccad5a159bfc12cd48f3da17c22c4a281b86f71f2fc70b7c1bbb62004b` |

- The two pickles are the BPE vocabulary and merges trained here on the mix, in the format the upstream code reads
  (`vocab = {id: bytes}` with 0 = `<|endoftext|>`, 1 = `<|pad|>`, 2-257 = the 256 bytes, then one token per merge;
  7,934 merges). They are plain Python containers of `bytes`. `tokenizers.json` is the same BPE in the format of the
  `tokenizers` library, which `tokenizza.py` uses because it is fast. Every tokenizer and generator trained on the
  mix needs these two pickles: a tokenizer trained with `base_config=data/mix/base/config.yaml` reads them from this
  folder.
- `config.yaml` is an unmodified copy of the authors' TinyStories configuration (`hazyresearch/ncm-checkpoints`,
  October 2026 release, revision `d342ce8aaea58830eef3b8ad473664673e41f692`, MIT licence; see [NOTICE](../../NOTICE)).
  It is used only as the description of the architecture. No official checkpoint belongs in this folder: tokenizers
  on the mix are trained from scratch.
- To tokenise with exactly this BPE without training it again:
  `mkdir -p data/mix/bpe && cp data/mix/base/bpe_*.pickle data/mix/base/tokenizers.json data/mix/bpe/`.
  Training it again on the same extracted texts gave byte-identical files on the study machine (checked on
  30 November 2026 with `tokenizers` 0.23.3, three threads); other versions of the library may differ, so compare
  the hashes above.

Pickle files can execute code when loaded: load only these (check the hashes) or the ones you produce yourself.

## Sources and licences

| Source | Where | Licence on its dataset card |
|---|---|---|
| TinyStories (Eldan and Li, 2023, [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)) | as pre-tokenised by the NCM authors, `hazyresearch/ncm-datasets`, folder `tinystories` (revision `6580ba41a4b0a976dde876fbe84d25327617b0e6`; apparently TinyStoriesV2-GPT4, inferred from the number of stories); decoded back to text here | CDLA-Sharing-1.0 (`roneneldan/TinyStories`); `hazyresearch/ncm-datasets` is tagged MIT |
| SimpleStories (Finke et al., 2025, [arXiv:2504.09184](https://arxiv.org/abs/2504.09184); synthetic text generated with gpt-4o-mini-2024-07-18) | `SimpleStories/SimpleStories`, revision `e63b8adc3b1a1bdc7cac5b500d150b71346b0628` | MIT |
| Cosmopedia, subset `stories` (Ben Allal et al., 2024; synthetic text generated with Mixtral-8x7B-Instruct-v0.1) | `HuggingFaceTB/cosmopedia`, revision `0ae6ec63f91742bd2d1eaef4f02232c55d719385` | Apache-2.0 |

Licences as shown on the dataset cards on 30 November 2026. The download script takes the revisions above: the
ones `main` pointed to when the study's files were downloaded (23 November 2026; file sizes checked again on
30 November).
