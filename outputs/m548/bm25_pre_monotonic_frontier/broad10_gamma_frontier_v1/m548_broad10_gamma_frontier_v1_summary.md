# M548 BM25-Pre Monotonic Frontier

M548 keeps the route strictly before BM25 and search-aware training.
It validates the M546 bounded monotonic output compiler as a dense-only
stage-one surface.

## Decision

- Teacher-fit selected checkpoint: `step300`.
- Selected gamma: `1.02562527`.
- Mean KL improvement: `13.23%`.
- Mean support cosine drop: `0.00029496`.
- The selected gamma is chosen by teacher-fit gates, not qrels.
- Retrieval row nearest selected gamma: `gamma_1p025625`.
- Dense-only retrieval delta: NDCG@10 `+0.00019`, Recall@100 `-0.00024`, O@100 `0.99414`.

## Teacher-Fit Frontier

| Checkpoint | Runs | Gamma Mean | Support Drop | Active Drop | KL Improvement | KL Relative | Passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `step100` | 3 | 1.00954815 | 0.00009159 | 0.00000000 | 0.01006437 | 5.46% | yes |
| `step200` | 3 | 1.01827836 | 0.00019442 | 0.00000000 | 0.01826550 | 9.90% | yes |
| `step300` | 3 | 1.02562527 | 0.00029496 | 0.00000000 | 0.02441120 | 13.23% | yes |

## Dense-Only Retrieval Frontier

| Source | Gamma | NDCG@10 | MAP@100 | R@100 | MRR@20 | O@100 | dNDCG | dR@100 | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `exact_dense` |  | 0.57263 | 0.43535 | 0.74803 | 0.65179 | 1.00000 | +0.00000 | +0.00000 | pass |
| `dense_fp16` |  | 0.57261 | 0.43536 | 0.74803 | 0.65179 | 0.99992 | -0.00002 | +0.00000 | pass |
| `row_int8` |  | 0.57269 | 0.43543 | 0.74799 | 0.65187 | 0.99660 | +0.00006 | -0.00004 | pass |
| `gamma_1p005` | 1.00500000 | 0.57260 | 0.43543 | 0.74808 | 0.65184 | 0.99872 | -0.00003 | +0.00005 | pass |
| `gamma_1p010` | 1.01000000 | 0.57269 | 0.43541 | 0.74790 | 0.65187 | 0.99750 | +0.00006 | -0.00013 | pass |
| `gamma_1p015` | 1.01500000 | 0.57276 | 0.43534 | 0.74787 | 0.65180 | 0.99648 | +0.00013 | -0.00016 | pass |
| `gamma_1p020` | 1.02000000 | 0.57271 | 0.43530 | 0.74789 | 0.65183 | 0.99539 | +0.00008 | -0.00014 | pass |
| `gamma_1p025` | 1.02500000 | 0.57286 | 0.43531 | 0.74784 | 0.65188 | 0.99427 | +0.00023 | -0.00019 | pass |
| `gamma_1p025625` | 1.02562527 | 0.57282 | 0.43531 | 0.74779 | 0.65188 | 0.99414 | +0.00019 | -0.00024 | pass |
| `gamma_1p030` | 1.03000000 | 0.57284 | 0.43530 | 0.74773 | 0.65190 | 0.99334 | +0.00021 | -0.00030 | fail |
| `gamma_1p040` | 1.04000000 | 0.57296 | 0.43525 | 0.74771 | 0.65181 | 0.99151 | +0.00033 | -0.00032 | fail |
| `gamma_1p050` | 1.05000000 | 0.57305 | 0.43538 | 0.74779 | 0.65203 | 0.98944 | +0.00042 | -0.00024 | fail |

## Interpretation

- The useful BM25-pre lever is a global monotonic magnitude exponent,
  not an unconstrained output compiler.
- Exact active support is preserved by construction for monotonic power;
  the only real tradeoff is KL improvement versus support geometry and
  dense-ranking overlap.
- If the retrieval frontier does not reveal a larger safe gamma, the
  current `~1.0256` gamma is already the practical pre-BM25 stopping
  point.  The next gain should then come from a separate BM25/search
  stage, not from further dense-only compiler tuning.

## Config

`{'m546_jsons': ['outputs/m546/frozen_output_compiler/broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5478/m546_broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5478.json', 'outputs/m546/frozen_output_compiler/broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5479/m546_broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5479.json', 'outputs/m546/frozen_output_compiler/broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5480/m546_broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5480.json'], 'm548_retrieval_json': 'outputs/m548/bm25_pre_monotonic_frontier/broad10_gamma_frontier_v1/m547_broad10_gamma_frontier_v1.json', 'overlap_at_100_floor': 0.994, 'recall_drop_floor': 0.0003, 'support_drop_floor': 0.0005}`
