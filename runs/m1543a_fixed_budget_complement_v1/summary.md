# M1543 Fixed-Budget Complement Audit

Decision: **stop_route_complement_family**.

## Gates

- Capacity rows: `1/3`
- Capacity authorized: `False`
- Retrieval authorized: `False`

## Equal-Budget Results

| Dataset | Source | NDCG@10 | MAP@100 | Recall@100 | MRR@20 | CUB | O@100 | Union |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | dense_equal_budget | 0.458739 | 0.232774 | 0.386586 | 0.697777 | 0.500551 | 1.000000 | 0.150267 |
| nfcorpus | bm25_equal_budget | 0.373678 | 0.180240 | 0.264577 | 0.606943 | 0.334128 | 0.437444 | 0.078255 |
| nfcorpus | route10_tail256 | 0.416831 | 0.202145 | 0.326039 | 0.612142 | 0.400366 | 0.535500 | 0.100339 |
| nfcorpus | union_tail256 | 0.462269 | 0.233448 | 0.367711 | 0.694060 | 0.485207 | 0.613800 | 0.128468 |
| nfcorpus | union_p1_rrf_a0125 | 0.457714 | 0.235865 | 0.371955 | 0.685065 | 0.485207 | 0.612300 | 0.128468 |
| nfcorpus | union_dense_upper | 0.463899 | 0.233952 | 0.365747 | 0.696031 | 0.485207 | 0.614200 | 0.128468 |
| scifact | dense_equal_budget | 0.848783 | 0.812670 | 0.980000 | 0.822607 | 0.980000 | 1.000000 | 0.150000 |
| scifact | bm25_equal_budget | 0.809339 | 0.774114 | 0.951667 | 0.790262 | 0.976667 | 0.301700 | 0.149055 |
| scifact | route10_tail256 | 0.799963 | 0.774211 | 0.895000 | 0.789526 | 0.905000 | 0.621000 | 0.100000 |
| scifact | union_tail256 | 0.848681 | 0.819878 | 0.970000 | 0.830269 | 0.990000 | 0.726900 | 0.150000 |
| scifact | union_p1_rrf_a0125 | 0.852468 | 0.823011 | 0.980000 | 0.832509 | 0.990000 | 0.722200 | 0.150000 |
| scifact | union_dense_upper | 0.849776 | 0.817024 | 0.970000 | 0.827381 | 0.990000 | 0.728300 | 0.150000 |
| fiqa | dense_equal_budget | 0.694897 | 0.641505 | 0.934806 | 0.752176 | 0.978056 | 1.000000 | 0.150000 |
| fiqa | bm25_equal_budget | 0.464721 | 0.408719 | 0.742675 | 0.533338 | 0.847841 | 0.293900 | 0.149015 |
| fiqa | route10_tail256 | 0.654173 | 0.599657 | 0.857306 | 0.709054 | 0.860417 | 0.631500 | 0.100000 |
| fiqa | union_tail256 | 0.690230 | 0.632784 | 0.933556 | 0.744585 | 0.951667 | 0.733300 | 0.150000 |
| fiqa | union_p1_rrf_a0125 | 0.680378 | 0.615875 | 0.924806 | 0.746366 | 0.951667 | 0.729000 | 0.150000 |
| fiqa | union_dense_upper | 0.694419 | 0.638576 | 0.933556 | 0.754259 | 0.951667 | 0.734300 | 0.150000 |

## Interpretation

The fixed semantic/lexical union does not add reliable equal-budget candidate capacity. Do not train a selector or reranker on it.
