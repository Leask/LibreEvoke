# M311 Ranking Policy Sweep

Best fixed policy: `bm25`

## Top Policies

| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle_best_of_policy_set` | 0.5318 | 0.4456 | 0.3622 | 0.2849 | 0.7490 |
| `bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p2_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p3_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p4_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p5_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p1_rrf_else_bm25` | 0.5275 | 0.4331 | 0.3542 | 0.2781 | 0.7333 |
| `bm25_plus_latent_add_w0p05` | 0.5244 | 0.4330 | 0.3529 | 0.2764 | 0.7304 |
| `bm25_plus_latent_add_w0p1` | 0.5200 | 0.4330 | 0.3529 | 0.2762 | 0.7293 |
| `bm25_plus_latent_add_w0p2` | 0.5140 | 0.4347 | 0.3534 | 0.2769 | 0.7290 |
| `bm25_plus_latent_add_w0p35` | 0.5058 | 0.4333 | 0.3498 | 0.2745 | 0.7218 |
| `bm25_plus_latent_add_w0p5` | 0.5023 | 0.4319 | 0.3448 | 0.2714 | 0.7141 |
| `bm25_plus_latent_add_w0p75` | 0.4936 | 0.4210 | 0.3268 | 0.2585 | 0.6847 |
| `bm25_plus_latent_add_w1p0` | 0.4875 | 0.3004 | 0.2523 | 0.1841 | 0.5413 |
| `bm25_latent_bm25_rrf` | 0.4907 | 0.2798 | 0.2386 | 0.1703 | 0.5163 |
| `gate_overlap10_ge0p0_rrf_else_bm25` | 0.4907 | 0.2622 | 0.2296 | 0.1602 | 0.4979 |
| `bm25_latent_bm25_score_fusion` | 0.4792 | 0.1466 | 0.1559 | 0.0955 | 0.3601 |
| `latent_bm25` | 0.0245 | 0.0088 | 0.0047 | 0.0019 | 0.0140 |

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
| `scifact` | `bm25_plus_latent_add_w0p2` | 0.6668 | 0.8786 | 0.6275 |
