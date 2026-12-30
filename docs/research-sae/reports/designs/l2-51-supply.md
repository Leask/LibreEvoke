# L2.51: source audit before another supervision experiment

[Series](l2-series.md) · [Previous result](../l2-50-frontgap.zh.md) · [NG80](../ng0001-ng0099/ng0080-execution-ledger.zh.md) · [Prior exposure](../l1-0-frozen-retrieval.zh.md)

After two failed document-weight correction screens, do not tune FiQA.
Before expanding training, characterize **existing** sources only. Question:
could the same document be queried in multiple ways, and how many distinct
evidence families really support such training? Neither the number of
question pairs nor an unmatched string counts as independent evaluation.

Verify NG85 pins for the three NG80 TRAIN preparation JSON files and NG67
documents. NG80 split files contain historical TRAIN and TRAIN diagnostic
together. Use selection.train indices only for all query text, label and
source analysis: 4,096 per domain in FEVER, HotpotQA and NQ. No L1 combined
query or ranking artifacts, FiQA inputs, test, validation, seal, download,
embeddings or GPU. The three labeled sources have known positives, **not**
human-verified negatives. Compare original queries with the L1.0 LightOn
public lists, pinned files and counts; report exact and normalized matches.
This is an exposure warning, not a filter.

Connect queries by NFKC + casefold + whitespace query equality, shared
positive ID or similarly normalized positive document. Report by domain
and pooled: group count, largest component, cross-domain incidence,
multi-positive queries, and exact document-text evidence with at least
two distinct normalized queries. A conservative repeat count collapses
all such groups in the same connected component. Report separately how
many repeated-text groups have independently worded, **sole** positives
(at most one normalized target per question). These can only suggest
positive invariance, not exhaustive equivalence.

Only consider a multi-view pilot if at least 256 distinct pooled components
have repeated sole-target texts and two individual sources each have at
least 64 such components within their domain. A common evidence family
must never cross training and assessment. Otherwise avoid treating aliases
as new supervision. No grade training or independent acceptance with this
audit, and no replacement sampling.
