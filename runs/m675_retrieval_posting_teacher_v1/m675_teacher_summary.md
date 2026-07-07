# M675 Retrieval-Constrained Posting Teacher Audit

- Datasets: `arguana, climate-fever, cqadupstack, dbpedia-entity, fever, fiqa, hotpotqa, msmarco, nfcorpus, nq, quora, scidocs, scifact, trec-covid, webis-touche2020`
- preserve_top_k: `95`
- Promoted positive events: `340`
- Dense-miss promoted share: `0.508824`

## Dataset Summary

| Dataset | Events | Dense-miss share | Mean BM25 rank | Mean shared atoms | Mean missing doc-head atoms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 0 | 0.000000 | 0.000 | 0.000 | 0.000 |
| `climate-fever` | 3 | 0.666667 | 15.333 | 10.667 | 29.333 |
| `cqadupstack` | 7 | 0.142857 | 17.714 | 18.286 | 26.857 |
| `dbpedia-entity` | 45 | 0.200000 | 21.200 | 16.889 | 26.844 |
| `fever` | 0 | 0.000000 | 0.000 | 0.000 | 0.000 |
| `fiqa` | 0 | 0.000000 | 0.000 | 0.000 | 0.000 |
| `hotpotqa` | 1 | 0.000000 | 7.000 | 11.000 | 30.000 |
| `msmarco` | 63 | 0.619048 | 24.857 | 24.079 | 23.508 |
| `nfcorpus` | 42 | 0.309524 | 9.905 | 13.952 | 27.905 |
| `nq` | 0 | 0.000000 | 0.000 | 0.000 | 0.000 |
| `quora` | 0 | 0.000000 | 0.000 | 0.000 | 0.000 |
| `scidocs` | 5 | 0.200000 | 10.400 | 16.000 | 26.000 |
| `scifact` | 2 | 0.500000 | 5.000 | 13.000 | 29.000 |
| `trec-covid` | 165 | 0.648485 | 8.776 | 35.024 | 19.194 |
| `webis-touche2020` | 7 | 0.000000 | 22.571 | 17.571 | 27.000 |

## Interpretation

M675 finds concrete promoted-positive teacher events from the M674 native same-query rule.  Because many events are dense-miss positives, the next compiler objective should not be dense-only mimic.  It should learn bounded query/posting deltas from these retrieval-constrained events while preserving dense support and native CUB floors.
