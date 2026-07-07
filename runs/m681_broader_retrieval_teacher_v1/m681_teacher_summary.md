# M681 Broader Retrieval-Constrained Teacher

M681 broadens M675 from M674-promoted events to all native top1000 qrels positives that are under-ranked outside top100.

## Macro Summary

- Positive qrels scanned: `39742`
- Top100 positives: `12913`
- Under-ranked positive events: `13885`
- Candidate-miss positives: `12944`
- Dense-miss event share: `0.832193`
- BM25 high-rank event share: `0.080879`
- M675 overlap share: `0.024487`
- Train/holdout events: `11810` / `2075`

## Dataset Summary

| Dataset | Positives | Top100 | Under-ranked | Candidate miss | Dense-miss share | BM25-high share | M675 overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arguana` | 100 | 100 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 |
| `climate-fever` | 292 | 273 | 17 | 2 | 0.294118 | 0.352941 | 0.176471 |
| `cqadupstack` | 787 | 528 | 151 | 108 | 0.662252 | 0.086093 | 0.046358 |
| `dbpedia-entity` | 3458 | 2548 | 631 | 279 | 0.543582 | 0.125198 | 0.071315 |
| `fever` | 109 | 109 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 |
| `fiqa` | 267 | 254 | 11 | 2 | 0.545455 | 0.000000 | 0.000000 |
| `hotpotqa` | 200 | 199 | 1 | 0 | 0.000000 | 1.000000 | 1.000000 |
| `msmarco` | 4102 | 2603 | 1366 | 133 | 0.814056 | 0.083455 | 0.046120 |
| `nfcorpus` | 3818 | 777 | 1577 | 1464 | 0.851617 | 0.079899 | 0.026633 |
| `nq` | 121 | 121 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 |
| `quora` | 275 | 275 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 |
| `scidocs` | 492 | 343 | 107 | 42 | 0.672897 | 0.112150 | 0.046729 |
| `scifact` | 116 | 112 | 3 | 1 | 0.666667 | 0.666667 | 0.666667 |
| `trec-covid` | 24673 | 3757 | 10005 | 10911 | 0.856472 | 0.075862 | 0.016492 |
| `webis-touche2020` | 932 | 914 | 16 | 2 | 0.187500 | 0.687500 | 0.437500 |

## Decision

M681 confirms that M675 was too narrow. The broader top1000 qrels teacher gives substantially more under-ranked positives and should be used before deepening the generated-posting compiler. The next stage should train a conservative query-side compiler on this broader teacher and evaluate only through full native shared15 gates.
