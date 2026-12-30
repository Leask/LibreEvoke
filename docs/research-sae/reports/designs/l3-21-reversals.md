# L3.21a: a fixed request whose support changes across natural texts

2026-12-29 UTC. Locked before opening any SNLI row. No T2, archived inputs,
official validation/test, model scoring, fitting or head selection at this stage.
Do not touch the [47 arms](l3-4-paired.md).

## Source and hypothesis

The [train-only shard](https://huggingface.co/datasets/stanfordnlp/snli/tree/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text)
of [SNLI](https://aclanthology.org/D15-1075/) (Bowman et al., 2015;
[card and CC BY-SA 4.0](https://huggingface.co/datasets/stanfordnlp/snli/blob/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/README.md)).
19,614,612 bytes, SHA-256 ef9a7b25d97390a62aeda7abe26aec8640600f50b818eaeb9107097d60ac6620,
550,152 rows. Keep in memory, never release source examples or train a release model.
No claim of pretraining independence. No pair/image ID in the three exposed columns.
These short English captions cannot certify product generalization.

[SimCSE](https://arxiv.org/abs/2104.08821) uses entailments and contradictions
for supervised training. [Gururangan et al.](https://aclanthology.org/N18-2017/)
show why hypothesis-only artifacts matter. Instead of predicting a label or
ranking the author's hypotheses from a shared premise, fix the **hypothesis**
as query. Compare two distinct premises that have explicit and different labels
for the same hypothesis. Any score term depending only on the hypothesis
cancels. Premise-only bias, annotation errors and unobserved image relations
remain. Probe evidence **support**, not general topical relevance: contradictions
may be very relevant in retrieval. No transfer as negatives to human ranking.

## Census and stop

- Exact text identity for fixed queries and explicit pairs. Count -1 separately.
  Drop whole pairs if any no-consensus or conflicting label. Exclude normalized
  self copies, empty texts and cross-role duplicates within the selected triples.
  Normal form: NFKC, casefold, ordered Unicode word tokens, no punctuation.
- Count E vs C and E vs N separately. Also count the stricter subgroups:
  identical vector of raw term frequencies on all distinct query words,
  then also equal document length in words. The latter guarantees equal BM25
  with that analyzer, not equal tokenizer features or equal English meaning.
  Never approximate missing judgments. For each group and contrast independently
  hash-order the exact questions and the documents within each grade with
  fixed prefix L321a. Greedily take the first valid pair of premises per
  question with no earlier selected canonical sentence on either side. Never
  cross the two contrast banks for training/evaluation; report overlap.
- Primary supply: E vs C. If <256 disjoint questions overall stop. If >=256
  but <256 raw-TF matches, use the broader bank only as a topic diagnostic.
  Prefer exact TF+length if >=256, else exact TF if >=256, else broad.
  Never fill one stratum from another. 256 allows a paired **frozen** probe;
  >=1,024 before considering any fitting, under a new lock. E vs N descriptive.
  Do not use outputs to pick a favorable slice. Repeat selection with a second
  traversal and check original judgments before scoring. No absolute retrieval,
  deployment, independent test or ordinary ranking claims.
