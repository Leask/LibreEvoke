# L3.22a: one request, two candidate generators, explicit positives and negatives

2026-12-29 UTC. Before opening a TRAIN row. No T2, other TRAIN banks,
model, sealed data, official validation/test or unjudged Wikipedia corpus.
No changes to the [full readout](l3-4-paired.md). This is a source audit,
not authorization to fit or score. Stop on identity or split mismatch.

## Motivation and source

[L3.21](../l3-21-support.zh.md) cannot validate actual search. In
[Rybak et al., §§3.6, 6.4](https://aclanthology.org/2024.lrec-main.1125.pdf)
the impact of annotated negatives depends on which generator nominated the
passages. This is not a claim of a causal effect in our system. A classifier
may exploit generator priors instead of answering the request. Can we get
**two explicitly judged contrasts from distinct retrieval processes on the
same request** and hold out whole new questions? Neither a name such as
hard-negatives nor a missing link implies a negative label.

Use only [ipipan/polqa](https://huggingface.co/datasets/ipipan/polqa/blob/d78d036ef08ab3b9f4d85a2893f4d3a0c95a6f37/README.md)
(CC BY-SA 4.0), revision d78d036ef08ab3b9f4d85a2893f4d3a0c95a6f37,
data/train.csv (56,242,880 bytes), SHA-256
628edcc3c023ccff4b68910f77da12152d3de9fb96704a3730c418feaace07ce.
Expected 5,000 question IDs; compare raw and distinct counts to the
card (27,131 positives and 34,904 negatives); report any differences
instead of forcing a count. No answers or annotator fields as model inputs.
No source rows, names or per-question identifiers in public outputs.
Text only in memory. No claims about exposure to the backbone or teacher.
A bank of judged documents is not the 7,097,322 passage collection.

## Pre-score rule

- Count raw, flagged, repeated, inconsistent and unmapped edges. Use the
  exact question ID and mapped passage ID; treat multiple occurrences as
  a **set of sources**. Reject any edge with conflicting relevance and any
  passage ID with multiple canonical Wikipedia texts. No union by title
  alone. Use only question and passage_wiki (no user answer or source cue).
  Count mismatches with passage_text; require nonempty mapped text.
- First report label balance by source. Quantify the artifact directly:
  cross-source pairs from these same questions may admit a source-only
  ranking; within either generator, any source-only score must tie.
  No labels outside TRAIN. No tuning from this statistic.
- N = neural hard-negatives, Z = BM25 + multilingual cross-encoder
  (zero-shot); H = human-proposed. For each question count availability of
  both signs in N and Z, then require each edge exclusive to its generator
  including H. Require four different Wikipedia article IDs in the strict
  bank, one passage per sign per generator. Count the relaxed version using
  distinct passage IDs even when articles repeat, not as a replacement.
- Independently report H/N and H/Z with the same rule. Do not pool them to
  augment an underpowered N/Z. Also measure deliberate H-positive vs N-negative
  sampling bias against the reverse; never choose the better source after
  seeing performance.
- Before a training pilot require >=512 strict N/Z questions remaining
  after grouping by normalized question, article IDs and normalized passage
  bodies across the entire mapped TRAIN graph, all label classes and all
  sources (no deleting bridges), with >=256 such roots, largest <=10% of
  strict questions. Report both the global and singleton counts. If this
  fails, reject that transfer design; do not cherry-pick around a giant
  component. If >=256 usable questions **within** a single generator and
  >=128 singleton roots for it, a separately locked frozen discrimination
  diagnostic is possible. Before any actual fitting also require tokenizer,
  near-duplicate and visibility checks, isolation and a fresh execution lock.
- Check the complete selection independently including duplicated rows and
  conflicts; all aggregate observations remain descriptive. If a source
  bias looks large, design source-balanced contrasts, not an adjustment of
  posting weights on the basis of pooled scores.
