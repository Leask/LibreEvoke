# M1540A Latent Terms Mechanism Smoke

Decision: **stop_at_smoke**.

## Training

| Epoch | nMSE | Recon cosine | Active features | Dead features |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.538679 | 0.839156 | 1.000000 | 0.000000 |
| 2 | 0.288262 | 0.918247 | 1.000000 | 0.000000 |
| 3 | 0.210526 | 0.941143 | 1.000000 | 0.000000 |

## Canary Matrix

| Dataset | Source | NDCG@10 | MAP@100 | R@100 | MRR@20 | CUB | Touch | Residual |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | reference_bm25 | 0.373678 | 0.180240 | 0.264577 | 0.606943 | 0.424319 | - | - |
| nfcorpus | reference_dense | 0.456607 | 0.226657 | 0.363209 | 0.705079 | 0.480976 | - | - |
| nfcorpus | exact_bge_dense | 0.459368 | 0.232711 | 0.386610 | 0.697637 | 0.814126 | - | - |
| nfcorpus | latent_full | 0.388306 | 0.171868 | 0.326184 | 0.612940 | 0.716740 | 0.882908 | 0.818910 |
| nfcorpus | latent_bounded | 0.271022 | 0.103169 | 0.259044 | 0.486742 | 0.568043 | 0.351832 | 0.589744 |
| scifact | reference_bm25 | 0.809339 | 0.774114 | 0.951667 | 0.790262 | 0.990000 | - | - |
| scifact | reference_dense | 0.809737 | 0.781423 | 0.980000 | 0.790750 | 1.000000 | - | - |
| scifact | exact_bge_dense | 0.848783 | 0.812670 | 0.980000 | 0.822607 | 1.000000 | - | - |
| scifact | latent_full | 0.696744 | 0.662194 | 0.960000 | 0.673412 | 0.980000 | 0.963495 | 1.000000 |
| scifact | latent_bounded | 0.522238 | 0.495970 | 0.884667 | 0.513613 | 0.980000 | 0.374430 | 0.000000 |
| fiqa | reference_bm25 | 0.464721 | 0.408719 | 0.742675 | 0.533338 | 0.922448 | - | - |
| fiqa | reference_dense | 0.712397 | 0.659115 | 0.921056 | 0.765938 | 0.974722 | - | - |
| fiqa | exact_bge_dense | 0.694897 | 0.641490 | 0.934806 | 0.752150 | 0.996667 | - | - |
| fiqa | latent_full | 0.530502 | 0.473766 | 0.839813 | 0.615772 | 0.980556 | 0.873505 | 0.882353 |
| fiqa | latent_bounded | 0.384334 | 0.323601 | 0.676321 | 0.466432 | 0.909710 | 0.357385 | 0.764706 |

## Gate

- Training healthy: `True`.
- Source passes: `2/3`.
- Cost passes: `0/3`.
- Scale authorized: `False`.

The run is a bounded mechanism test, not a reproduction of the 
paper's 30B-token training scale. Qrels are evaluation-only.
