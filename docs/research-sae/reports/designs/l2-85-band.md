# L2.85: change the opposition, not the objective

[Prospective mining choice](../l2-84-mine.zh.md) ·
[Original operator](l2-75-projection.md) · [Series](l2-series.md)

The prior source diagnostics could coincide with *less* learnable
opponents. Neighboring passages may be near-duplicates, unjudged
positives or missing cues from the fixed sparse support. Do not
use new pseudo-negative labels. Test one change on previously
exposed Bengali FIT. Neither L2.76 data nor outcome enters this
experiment. Its job must exit and release GPU0 before encoding.

## Inputs and capture

Lock c8401's single chosen Band slate and reject drift, including
article, title, text and normalized-query isolation. Reconstruct
the slate on the compute node against the archived hash; L2.84
deliberately saved no IDs. Preserve all 531 questions and 243
groups, five a7401 training sides, 32 nonjudged passages per
training question. No paired held training. Require the three
slate fingerprints, 14,636 distinct selected passages of which
14,148 are outside the 3,530-document cache. Only use the Band
IDs. Do not add scores for the other slates. Check that nonjudged
teacher prefixes do not coincide with any held judgment within
their training side.

Reuse all teacher query embeddings and old passage embeddings
from t7011 and their frozen input identity. Only newly required
unique title-newline-body prefixes (strip, then 768 characters)
are eligible for encoding. Use pinned local WeMM 9B weights
and text loader, original 4-item batch, offline-only environment,
same PyTorch/Transformers, inference only. Reproduce eight frozen
passage anchors against old vectors (cos >=.998) before expanding;
verify 32, 256, each block and final coverage, finite unit
vectors and replay of single-item witnesses. No scores for
alternate teachers, no new targets. Store local numeric
artifacts with individual hashes and exclusive creation. Abort
on threshold or resource failure. No overlapping GPU writers.

## Controlled intervention

Compare the unchanged stored L2.75 Token and human-only matrix,
Hybrid, Semantic, and the new Band and WrongBand. Use original
token states, atom dictionary, Q64/D192, BM25 coefficient and
document codes. One new pair of fits per fold. Preserve the
original historical per-query scale for *both* the human and
background tables. Only substitute the 32 background rows and
their normalized WeMM similarities, using the same fold-local
wrong-query permutation and unchanged human-only feasible anchor.
Keep FP64, Frank-Wolfe, regularizer, spectral .25, and post-fit
human guard as in p7502. No amplitude change, model selection,
reranking, second retrieval or extra document reads at inference.
Require the cached controls, exact query mass, support, visits
and training-side isolation. Save weights and traces before any
new held predictions. Check the new training tables against direct
scores, and all old controls at 32, 256 and 531 where available.

## Admission

Only Band may advance. Measure all 297,265 documents per topic
including ties, with an independent complete sort on the first
32 topics. Use fixed source out-of-fold predictions; 4,096
paired component draws with seed 28201. Require nDCG@10 gains
>=.005 over Hybrid and Semantic, >=.002 over Token, Human and
WrongBand, all paired lower bounds positive and paired R@100
lower bounds >=-.002 against those same five controls. All folds
must respect the human guard. Report directional displacement
and controls even if negative. A pass only licenses a later
prospective transfer experiment. Do not use the existing Hindi
pilot again, change its criteria, open reserved results, expand
capacities or tune this candidate on the observed differences.

On failure, distinguish failure to learn the teacher's shape
from no downstream improvement. Inspect whether student atom
contributions can represent its contrasts, and whether near and
boundary regions favor conflicting directions, before spending
more teacher compute. Do not infer independent generalization,
latency or storage advantage from any FIT result.
