# M724 Top-Rank Disturbance Trace

M724 traces the M723 useful-gain tradeoff queries through the native P1.3 postings scorer to identify why M721b hurts early-rank metrics.

## Mechanism Counts

| Mechanism | Queries |
| --- | ---: |
| `first_relevant_demoted` | 3 |
| `nonrelevant_top10_intrusion` | 3 |
| `rank_metric_small_perturbation` | 73 |
| `relevant_top10_replaced_by_nonrel` | 2 |

## Worst Traces

| Dataset | Query | Mechanism | dNDCG@10 | dMAP@100 | dMRR@20 | First rel base -> cand | Removed relevant top10 | Added nonrel top10 |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| `nfcorpus` | `PLAIN-248` | `first_relevant_demoted` | -0.081229 | -0.016098 | -0.500000 | 1 -> 2 | 0 | 0 |
| `scidocs` | `b2a20116c0609e23d3adfeaa604500fddca66178` | `relevant_top10_replaced_by_nonrel` | -0.098039 | -0.005455 | +0.000000 | 1 -> 1 | 1 | 1 |
| `cqadupstack` | `android_51645` | `first_relevant_demoted` | -0.020566 | -0.017816 | -0.050000 | 4 -> 5 | 0 | 0 |
| `quora` | `4490` | `rank_metric_small_perturbation` | -0.032532 | -0.055556 | +0.000000 | 1 -> 1 | 0 | 0 |
| `msmarco` | `527433` | `rank_metric_small_perturbation` | -0.064597 | -0.000290 | +0.000000 | 1 -> 1 | 0 | 0 |
| `nfcorpus` | `PLAIN-850` | `relevant_top10_replaced_by_nonrel` | -0.063621 | +0.001622 | +0.000000 | 1 -> 1 | 1 | 1 |
| `climate-fever` | `9` | `rank_metric_small_perturbation` | -0.020566 | -0.035000 | +0.000000 | 2 -> 2 | 0 | 0 |
| `trec-covid` | `34` | `rank_metric_small_perturbation` | -0.042414 | -0.003580 | +0.000000 | 1 -> 1 | 1 | 0 |
| `fiqa` | `594` | `rank_metric_small_perturbation` | -0.014025 | -0.023810 | +0.000000 | 1 -> 1 | 0 | 0 |
| `nfcorpus` | `PLAIN-1028` | `first_relevant_demoted` | -0.011965 | -0.011111 | -0.011111 | 9 -> 10 | 0 | 0 |
| `dbpedia-entity` | `INEX_LD-20120232` | `rank_metric_small_perturbation` | +0.000000 | -0.012734 | +0.000000 | 1 -> 1 | 0 | 0 |
| `msmarco` | `443396` | `rank_metric_small_perturbation` | +0.000000 | -0.010081 | +0.000000 | 1 -> 1 | 0 | 0 |
| `dbpedia-entity` | `INEX_LD-20120311` | `rank_metric_small_perturbation` | +0.000000 | -0.009154 | +0.000000 | 1 -> 1 | 0 | 0 |
| `cqadupstack` | `android_44220` | `rank_metric_small_perturbation` | +0.000000 | -0.008275 | +0.000000 | 1 -> 1 | 0 | 0 |
| `nfcorpus` | `PLAIN-280` | `rank_metric_small_perturbation` | +0.000000 | -0.006322 | +0.000000 | 1 -> 1 | 0 | 0 |
| `fiqa` | `4641` | `rank_metric_small_perturbation` | +0.000000 | -0.003539 | +0.000000 | 1 -> 1 | 0 | 0 |
| `nfcorpus` | `PLAIN-320` | `nonrelevant_top10_intrusion` | +0.000000 | -0.003476 | +0.000000 | 18 -> 18 | 0 | 1 |
| `scidocs` | `3136f52540fb7925998eff94e9c016d2e1a6fe12` | `rank_metric_small_perturbation` | +0.000000 | -0.003030 | +0.000000 | 1 -> 1 | 0 | 0 |
| `dbpedia-entity` | `INEX_LD-2012339` | `rank_metric_small_perturbation` | +0.000000 | -0.002946 | +0.000000 | 1 -> 1 | 0 | 0 |
| `dbpedia-entity` | `INEX_XER-94` | `rank_metric_small_perturbation` | +0.000000 | -0.002933 | +0.000000 | 1 -> 1 | 0 | 0 |
| `dbpedia-entity` | `INEX_LD-2012369` | `rank_metric_small_perturbation` | +0.000000 | -0.002865 | +0.000000 | 1 -> 1 | 0 | 0 |
| `dbpedia-entity` | `INEX_LD-2009074` | `rank_metric_small_perturbation` | +0.000000 | -0.002646 | +0.000000 | 1 -> 1 | 0 | 0 |
| `cqadupstack` | `android_19971` | `rank_metric_small_perturbation` | +0.000000 | -0.002574 | +0.000000 | 1 -> 1 | 0 | 0 |
| `webis-touche2020` | `3` | `rank_metric_small_perturbation` | +0.000000 | -0.002548 | +0.000000 | 1 -> 1 | 0 | 0 |
| `dbpedia-entity` | `INEX_LD-2012372` | `rank_metric_small_perturbation` | +0.000000 | -0.002460 | +0.000000 | 1 -> 1 | 0 | 0 |
| `webis-touche2020` | `34` | `rank_metric_small_perturbation` | +0.000000 | -0.002273 | +0.000000 | 1 -> 1 | 0 | 0 |
| `trec-covid` | `15` | `rank_metric_small_perturbation` | +0.000000 | -0.002198 | +0.000000 | 1 -> 1 | 0 | 0 |
| `webis-touche2020` | `46` | `rank_metric_small_perturbation` | -0.002118 | +0.000000 | +0.000000 | 1 -> 1 | 0 | 0 |
| `nfcorpus` | `PLAIN-541` | `rank_metric_small_perturbation` | +0.000000 | -0.002083 | +0.000000 | 1 -> 1 | 0 | 0 |
| `webis-touche2020` | `27` | `rank_metric_small_perturbation` | +0.000000 | -0.002000 | +0.000000 | 1 -> 1 | 0 | 0 |

## Interpretation

M724 shows most harms are small metric perturbations rather than a single severe mechanism.  The next gate should start with conservative scale or per-query movement confidence.
