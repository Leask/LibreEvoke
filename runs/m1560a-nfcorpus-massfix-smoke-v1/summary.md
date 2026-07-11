# M1560A Dense-Neighborhood Posting Capacity

Decision: **stop_graph_route_source_before_training**.

- M1542 parity max abs: `0.000e+00`
- M1542 parity passed: `True`

## Dense Candidate Surface

| Dataset | Variant | O@100 | O@256 | Recall@100 | NDCG@10 | CUB | Reads | Union |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nfcorpus | `exact_bge_dense` | 1.000000 | 1.000000 | 0.386586 | 0.458739 | 0.812651 | 1.000000 | 0.484731 |
| nfcorpus | `centroid_dual_centroid` | 0.644300 | 0.490156 | 0.355283 | 0.455250 | 0.492528 | 0.172981 | 0.150267 |
| nfcorpus | `centroid_dual_oracle` | 0.734400 | 0.526094 | 0.332412 | 0.434107 | 0.465342 | 0.168580 | 0.150267 |
| nfcorpus | `graph_dual_centroid` | 0.629300 | 0.481563 | 0.350124 | 0.451372 | 0.499182 | 0.168614 | 0.150267 |
| nfcorpus | `graph_dual_oracle` | 0.708000 | 0.506367 | 0.353979 | 0.446407 | 0.489935 | 0.165007 | 0.150267 |

## Route Structure

| Dataset | Centroid edge coverage | Graph edge coverage |
| --- | ---: | ---: |
| nfcorpus | 0.614836 | 0.672882 |

## Gates

- Codebook: `False`
- Query router: `False`
- Graph oracle O@100 gain over centroid oracle: `-0.026400`
- Fanout4 extension: `False`
