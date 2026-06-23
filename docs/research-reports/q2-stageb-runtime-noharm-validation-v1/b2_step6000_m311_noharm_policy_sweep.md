# M311 Ranking Policy Sweep

Best fixed policy: `gate_overlap10_ge0p1_rrf_else_bm25`

## Top Policies

| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle_best_of_policy_set` | 0.5317 | 0.4463 | 0.3622 | 0.2842 | 0.7488 |
| `gate_overlap10_ge0p1_rrf_else_bm25` | 0.5275 | 0.4347 | 0.3551 | 0.2789 | 0.7351 |
| `bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p2_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p3_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p4_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p5_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `bm25_plus_latent_add_w0p05` | 0.5240 | 0.4329 | 0.3529 | 0.2764 | 0.7303 |
| `bm25_plus_latent_add_w0p1` | 0.5201 | 0.4333 | 0.3532 | 0.2766 | 0.7298 |
| `bm25_plus_latent_add_w0p2` | 0.5142 | 0.4338 | 0.3529 | 0.2763 | 0.7280 |
| `bm25_plus_latent_add_w0p35` | 0.5074 | 0.4335 | 0.3496 | 0.2745 | 0.7221 |
| `bm25_plus_latent_add_w0p5` | 0.5012 | 0.4315 | 0.3444 | 0.2712 | 0.7131 |
| `bm25_plus_latent_add_w0p75` | 0.4947 | 0.4210 | 0.3272 | 0.2582 | 0.6852 |
| `bm25_plus_latent_add_w1p0` | 0.4869 | 0.2990 | 0.2502 | 0.1814 | 0.5373 |
| `bm25_latent_bm25_rrf` | 0.4906 | 0.2776 | 0.2364 | 0.1669 | 0.5119 |
| `gate_overlap10_ge0p0_rrf_else_bm25` | 0.4905 | 0.2570 | 0.2250 | 0.1538 | 0.4888 |
| `bm25_latent_bm25_score_fusion` | 0.4825 | 0.1453 | 0.1549 | 0.0935 | 0.3586 |
| `latent_bm25` | 0.0217 | 0.0106 | 0.0050 | 0.0023 | 0.0143 |

## Noharm Eligible Policies

- `gate_overlap10_ge0p2_rrf_else_bm25`
- `gate_overlap10_ge0p3_rrf_else_bm25`
- `gate_overlap10_ge0p4_rrf_else_bm25`
- `gate_overlap10_ge0p5_rrf_else_bm25`

## Per Dataset Bests

| Dataset | Best Policy | NDCG@10 | Recall@100 | MAP@100 |
| --- | --- | ---: | ---: | ---: |
| `fiqa` | `bm25` | 0.2376 | 0.5082 | 0.1889 |
| `nfcorpus` | `bm25` | 0.3058 | 0.2360 | 0.1385 |
| `scifact` | `bm25_plus_latent_add_w0p2` | 0.6655 | 0.8777 | 0.6258 |
