# M696 Source Gap Attribution

M696 decomposes the M695 gap between qrels-free corpus-positive sources and the oracle teacher-positive source.

## Aggregate

| Item | Value |
| --- | ---: |
| Queries | 29 |
| Target atoms | 448 |
| Q-free visible share | 0.263393 |
| Oracle visible share | 0.937500 |
| Inference-head visible share | 0.214286 |
| Oracle-visible q-free-missing atoms | 303 |
| Gap atom share | 0.676339 |

## Gap Buckets

- Source doc in native feature rows: 303
- Source doc already in support source pool: 254
- Support rank buckets: le_48: 172, le_96: 82, le_192: 31, le_500: 18, le_1000: 0, absent: 0
- Composite rank buckets: le_48: 195, le_96: 65, le_192: 28, le_500: 15, le_1000: 0, absent: 0
- Fused rank buckets: le_48: 0, le_96: 0, le_192: 265, le_500: 24, le_1000: 14, absent: 0
- BM25 rank buckets: le_48: 57, le_96: 41, le_192: 50, le_500: 57, le_1000: 19, absent: 79
- P1 rank buckets: le_48: 0, le_96: 8, le_192: 248, le_500: 44, le_1000: 3, absent: 0

## Interpretation

M696 attributes much of the gap to atom-level truncation after source documents are already present. Redesign atom quotas next.

## Decision

Do not deepen compiler training yet. Next change atom quota and atom-source admission, because the document source is already available.
