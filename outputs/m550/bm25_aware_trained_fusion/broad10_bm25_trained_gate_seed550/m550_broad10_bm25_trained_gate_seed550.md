# M550 BM25-Aware Trained Fusion

M550 trains a global residual scorer over M549 + lexical BM25
candidate unions.  It uses qrels only for train queries; heldout
queries are the promotion surface.

## Config

- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`
- Train fraction: `0.6`
- Candidate top-k: `1000`
- Residual scale: `0.25`
- Epochs: `80`
- Pair count: `328960`
- Gate alpha: `0.1`
- Gate threshold: `0.11000`
- Gate train selected fraction: `0.84013`

## Heldout Selection

- Best heldout source: `m549_bm25_zblend_a010`
- Heldout NDCG@10: `0.58735`
- Heldout delta NDCG@10 vs exact dense: `0.01515`
- Heldout delta Recall@100 vs exact dense: `0.00624`

## Heldout Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | dNDCG | dR@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.40374 | 0.28775 | 0.59426 | 0.48279 | -0.16846 | -0.15642 |
| `exact_dense` | 0.57220 | 0.43642 | 0.75068 | 0.64444 | 0.00000 | 0.00000 |
| `m549_bm25_zblend_a005` | 0.58310 | 0.44382 | 0.75406 | 0.64984 | 0.01090 | 0.00338 |
| `m549_bm25_zblend_a010` | 0.58735 | 0.44793 | 0.75692 | 0.65682 | 0.01515 | 0.00624 |
| `m549_bm25_zblend_a015` | 0.58613 | 0.44818 | 0.75567 | 0.65455 | 0.01393 | 0.00499 |
| `m549_bm25_zblend_a018` | 0.58497 | 0.44748 | 0.75363 | 0.65766 | 0.01277 | 0.00295 |
| `m549_bm25_zblend_a020` | 0.58471 | 0.44686 | 0.75381 | 0.65591 | 0.01251 | 0.00313 |
| `m549_bm25_zblend_a030` | 0.58145 | 0.44323 | 0.75138 | 0.65005 | 0.00925 | 0.00070 |
| `m549_tail768` | 0.57243 | 0.43659 | 0.75050 | 0.64458 | 0.00023 | -0.00018 |
| `m550_trained_gate_a010` | 0.58705 | 0.44758 | 0.75643 | 0.65657 | 0.01485 | 0.00575 |
| `m550_trained_residual` | 0.52763 | 0.40635 | 0.72487 | 0.60581 | -0.04457 | -0.02581 |

## Train Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | dNDCG | dR@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.40600 | 0.27737 | 0.58065 | 0.47780 | -0.16741 | -0.16667 |
| `exact_dense` | 0.57341 | 0.43573 | 0.74732 | 0.65465 | 0.00000 | 0.00000 |
| `m549_bm25_zblend_a005` | 0.58677 | 0.44466 | 0.75257 | 0.66127 | 0.01336 | 0.00525 |
| `m549_bm25_zblend_a010` | 0.59376 | 0.44877 | 0.75443 | 0.66780 | 0.02035 | 0.00711 |
| `m549_bm25_zblend_a015` | 0.59704 | 0.44926 | 0.75527 | 0.66984 | 0.02363 | 0.00795 |
| `m549_bm25_zblend_a018` | 0.59589 | 0.44793 | 0.75527 | 0.66752 | 0.02248 | 0.00795 |
| `m549_bm25_zblend_a020` | 0.59507 | 0.44742 | 0.75456 | 0.66792 | 0.02166 | 0.00724 |
| `m549_bm25_zblend_a030` | 0.58821 | 0.44037 | 0.74828 | 0.66097 | 0.01480 | 0.00096 |
| `m549_tail768` | 0.57358 | 0.43578 | 0.74741 | 0.65481 | 0.00017 | 0.00009 |
| `m550_trained_gate_a010` | 0.59393 | 0.44894 | 0.75421 | 0.66808 | 0.02052 | 0.00689 |
| `m550_trained_residual` | 0.51909 | 0.39919 | 0.71958 | 0.61217 | -0.05432 | -0.02774 |

## All Macro

| Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | dNDCG | dR@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.40515 | 0.28117 | 0.58537 | 0.47993 | -0.16748 | -0.16266 |
| `exact_dense` | 0.57263 | 0.43535 | 0.74803 | 0.65179 | 0.00000 | 0.00000 |
| `m549_bm25_zblend_a005` | 0.58490 | 0.44375 | 0.75267 | 0.65818 | 0.01227 | 0.00464 |
| `m549_bm25_zblend_a010` | 0.59045 | 0.44785 | 0.75494 | 0.66396 | 0.01782 | 0.00691 |
| `m549_bm25_zblend_a015` | 0.59179 | 0.44822 | 0.75487 | 0.66425 | 0.01916 | 0.00684 |
| `m549_bm25_zblend_a018` | 0.59066 | 0.44712 | 0.75405 | 0.66355 | 0.01803 | 0.00602 |
| `m549_bm25_zblend_a020` | 0.59010 | 0.44655 | 0.75361 | 0.66319 | 0.01747 | 0.00558 |
| `m549_bm25_zblend_a030` | 0.58473 | 0.44073 | 0.74859 | 0.65660 | 0.01210 | 0.00056 |
| `m549_tail768` | 0.57279 | 0.43545 | 0.74802 | 0.65195 | 0.00016 | -0.00001 |
| `m550_trained_gate_a010` | 0.59044 | 0.44782 | 0.75462 | 0.66404 | 0.01781 | 0.00659 |
| `m550_trained_residual` | 0.52261 | 0.40129 | 0.72080 | 0.61200 | -0.05002 | -0.02723 |

## Residual Weights

| Feature | Weight |
| --- | ---: |
| `base_z` | -0.146043 |
| `bm25_z` | -0.431714 |
| `base_rr` | 0.009430 |
| `bm25_rr` | 0.013387 |
| `base_log_rank` | -0.005619 |
| `bm25_log_rank` | -0.009722 |
| `base_top10` | -0.021414 |
| `bm25_top10` | -0.012354 |
| `base_top100` | -0.088637 |
| `bm25_top100` | -0.155007 |
| `base_bm25_product` | 0.046217 |
| `bm25_minus_base` | -0.285651 |
| `bm25_abs_gap` | 0.138864 |
| `bm25_z_overlap100` | -0.143489 |
| `base_z_overlap100` | -0.053164 |
| `bm25_z_margin_delta` | 0.011500 |
| `base_z_margin_delta` | 0.057832 |
| `bm25_z_query_len` | -0.104083 |
| `base_z_query_len` | -0.025868 |

## Query Gate Weights

| Feature | Weight |
| --- | ---: |
| `overlap100` | -0.021146 |
| `base_margin` | -0.274163 |
| `bm25_margin` | -0.035041 |
| `margin_delta` | 0.070129 |
| `query_len` | 0.065679 |
| `base_top20_max_z` | -0.155113 |
| `bm25_top20_max_z` | -0.058481 |
| `base_top20_mean_z` | 0.085988 |
| `bm25_top20_mean_z` | -0.018400 |
