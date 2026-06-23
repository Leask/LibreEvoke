# M311 Ranking Policy Sweep

Best fixed policy: `bm25`

## Top Policies

| Policy | Recall@100 | MRR@20 | NDCG@10 | MAP@100 | Objective |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle_best_of_policy_set` | 0.5318 | 0.4456 | 0.3624 | 0.2850 | 0.7492 |
| `bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p2_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p3_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p4_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p5_rrf_else_bm25` | 0.5274 | 0.4337 | 0.3553 | 0.2785 | 0.7349 |
| `gate_overlap10_ge0p1_rrf_else_bm25` | 0.5275 | 0.4336 | 0.3544 | 0.2781 | 0.7337 |
| `bm25_plus_latent_add_w0p05` | 0.5245 | 0.4330 | 0.3529 | 0.2764 | 0.7305 |
| `bm25_plus_latent_add_w0p1` | 0.5200 | 0.4330 | 0.3529 | 0.2762 | 0.7293 |
| `bm25_plus_latent_add_w0p2` | 0.5137 | 0.4347 | 0.3534 | 0.2769 | 0.7290 |
| `bm25_plus_latent_add_w0p35` | 0.5070 | 0.4333 | 0.3499 | 0.2746 | 0.7223 |
| `bm25_plus_latent_add_w0p5` | 0.5009 | 0.4318 | 0.3448 | 0.2714 | 0.7136 |
| `bm25_plus_latent_add_w0p75` | 0.4930 | 0.4206 | 0.3268 | 0.2584 | 0.6844 |
| `bm25_plus_latent_add_w1p0` | 0.4889 | 0.3002 | 0.2512 | 0.1827 | 0.5399 |
| `bm25_latent_bm25_rrf` | 0.4905 | 0.2800 | 0.2394 | 0.1718 | 0.5179 |
| `gate_overlap10_ge0p0_rrf_else_bm25` | 0.4906 | 0.2648 | 0.2301 | 0.1604 | 0.4992 |
| `bm25_latent_bm25_score_fusion` | 0.4812 | 0.1477 | 0.1571 | 0.0961 | 0.3624 |
| `latent_bm25` | 0.0243 | 0.0095 | 0.0051 | 0.0020 | 0.0145 |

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
| `scifact` | `bm25_plus_latent_add_w0p2` | 0.6668 | 0.8777 | 0.6275 |
