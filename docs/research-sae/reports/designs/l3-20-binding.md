# L3.20: Does a posting carry the right argument role?

2026-12-29 UTC. Freeze before model output. Diagnostic development only.
The pinned T2 comparison is unchanged. No held corpus, answer keys, new
external data or Rio jobs. This does not authorize a new full encoder.

[L2.38](../l2-38a-wordorder.zh.md) reversed words without changing the
correct answer. [L1.11](../l1-11-cross.zh.md) used opposite human preferences.
[L3.4s](../l3-4-origin.zh.md) identified actual winning token positions.
Here each direction has a different correct answer by construction. Even
with the same two endpoints, either can occur first in both roles.
Motivation: [argument swaps](https://aclanthology.org/2022.acl-short.71/),
[ordering vs binding](https://arxiv.org/abs/2409.05448), and the
[bidirectional criterion](https://aclanthology.org/2024.eacl-long.139/).
This is not a replication of any of these studies.

Hypothesis: the frozen head input already separates source from destination.
If this transfers to an unseen vocabulary and wording, routing retained
atoms by the role of the token that supplied them should recover both directions
without increasing complete-list visits. If only an annotation-assisted routing
works, the supervised readout, not an expensive new index, is the next question.

## Data and readout

- Three authored catalogs: language translation, parcel routes, file conversion.
  Twelve distinct English names each. Two sentence forms per role (source first,
  destination first). Both directions of every unordered pair, and four layout
  crosses. Each document describes just one directed service. No claim about
  actual products or real-world relevance. No filtering of errors or entities.
  The four-name prefix is a plumbing check, not model selection. Exact wording
  and order fixed in the source before inference.
- One held domain at a time. Fit exclusively on the other two with all templates.
  Never use held tags to route learned queries or documents. Each layout of the
  held catalog is an independent full 132-document search for its 132 queries.
  Keep endpoints and all other competitors. Do not pool the three dictionaries
  of trained heads into a single deployment claim. Splits share templates
  internally, prepositions across domains and the same English backbone.
- Original CPU mSlideOn, seed 31011, batch 8, tokenizer witness, Q64/D192,
  retained FP16 impacts. Assign each positive posting to its first winning
  native token after per-token top-32. Check pooled replay. Project nothing.
  Tag subwords intersecting the two endpoint spans; all other positions,
  including markers, are neutral. No external parse at test time.
- Fit one shared three-way ridge readout on unit head input rows (128),
  plus intercept. Each class total weight 1/3. Penalty 0.001 times squared
  Frobenius norm including intercept. No tuning. A routed key is
  3 * atom + class, one child only. Pure routing preserves positive posting
  count and magnitude, not key width. Shared nonzero support between a
  query and document can only shrink. Check actual lists and dictionary size.
- Compare unchanged, annotation-assisted roles, first vs second endpoint
  (assisted position shortcut), learned, training with independent seeded
  within-sentence source/target swaps (31011), and learned with document-side
  predictions inverted. All share the underlying frozen codes. Report BM25
  alone as well. BM25 uses English casefolded alphabetic words, the existing
  lexical scorer and frozen L3.4 scale. Assert both directions tied by BM25.
  Scores use one sum over two namespaces; no shortlist or reranking.
- Per domain and layout, report strict both-direction success (ties fail),
  and strict full top-1. For a two by two score block S, write margins
  m = S00 - S01, n = S11 - S10. Both win iff m+n > |m-n|:
  the interaction must beat the common document preference. Count positive
  interaction separately. Report mean and nearest-rank p95 visits, plus
  positive key counts. Check both directions by direct sparse intersection.
  Report held token confusion, including neutral leakage. No IID intervals
  over overlapping pairs or templates.
- Promote only to a new, independently designed mechanism check if the learned
  hybrid beats unchanged, position and swapped-label training by >= 0.10
  both-directions on the mean of the two opposite layouts in at least two
  domains, loses <= 0.02 strict full top-1 averaged over all four layouts in
  each domain vs unchanged, and visits do not increase. Also report whether
  annotation-assisted routing beats unchanged by >= 0.10 on opposite layouts
  in at least two domains. Do not interpret it as a numerical upper bound.
  No new natural-language training or expansion from this result alone.

Run the four-name plumbing check then two complete passes, single CPU math
thread, under 300 seconds and 4 GiB process peak per pass. Check all outputs
except timings and peak memory. Preserve failures, do not select a template
or domain post hoc. Keep only aggregates, program/data digests and receipts.
This is a low-cost test of a representation mechanism, not a substitute for
real human judgments, full T2, Dense, held families, index bytes or latency.
