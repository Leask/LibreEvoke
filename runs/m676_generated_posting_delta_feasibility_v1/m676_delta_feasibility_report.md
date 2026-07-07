# M676 Generated-Posting Delta Feasibility Audit

This is an oracle feasibility audit. It uses M675 qrels-positive document atoms at evaluation time and is not a deployable model.

## Surface Summary

| Source | Queries | Target hit@100 | Recall@100 | MAP@100 | NDCG@10 | MRR@20 | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 136 | 0.000000 | 0.408907 | 0.333115 | 0.657345 | 0.891506 | 1.000000 |
| `m674` | 136 | 1.000000 | 0.470810 | 0.337941 | 0.657345 | 0.891506 | 1.000000 |
| `append8_s0.1_shared1.25` | 136 | 0.399142 | 0.441290 | 0.342537 | 0.666077 | 0.900072 | 0.947136 |

## Variant Grid

| Variant | Target hit@100 | dRecall vs baseline | dMAP vs baseline | dNDCG vs baseline | dMRR vs baseline | Top95 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `append4_s0.05_shared1` | 0.068995 | 0.005546 | 0.001727 | 0.002978 | -0.000031 | 0.990557 |
| `append4_s0.05_shared1.25` | 0.156373 | 0.018032 | 0.002852 | 0.003927 | 0.000225 | 0.967879 |
| `append4_s0.1_shared1` | 0.151593 | 0.017816 | 0.004134 | 0.005157 | 0.001089 | 0.981734 |
| `append4_s0.1_shared1.25` | 0.230270 | 0.023741 | 0.004870 | 0.005789 | 0.001476 | 0.959520 |
| `append8_s0.05_shared1` | 0.151593 | 0.016280 | 0.003712 | 0.003574 | 0.001195 | 0.984907 |
| `append8_s0.05_shared1.25` | 0.282966 | 0.027295 | 0.005823 | 0.004564 | 0.008774 | 0.956269 |
| `append8_s0.1_shared1` | 0.261520 | 0.027876 | 0.007087 | 0.007818 | 0.004543 | 0.971672 |
| `append8_s0.1_shared1.25` | 0.399142 | 0.032383 | 0.009422 | 0.008732 | 0.008566 | 0.947136 |

## Decision

The best oracle delta does not beat the deterministic M674 target hit rate.  Use M675/M674 as a teacher source, but train a bounded compiler rather than copying this raw document-atom delta policy.
