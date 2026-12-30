# L3.1b: a small real fit, not another proxy or a validation pass

2026-12-29 UTC. Before extracting the T2 model features.
[Assignment and endpoints](l3-1-first.md) · [Controls](../l3-0-anchor.zh.md)
· [Series acceptance](l2-series.md).

Use only ta3103 receipt
`f0f506bb03166623ff9e13d65adb2c484f4f142367b24cf4cdd8a234f08ec125`.
No old evaluation questions. General TRAIN has a largest group of
233/2048, so explicitly keep the original estimand and the sensitivity
analysis; do not choose a less clustered draw. Those questions and the
1,249 depth transfer questions are not training examples. No inspection
of the third pair, even for early stopping. No test set access.

## Why a shared map

[Wikum et al., section 3](https://arxiv.org/html/2610.02749v1#S3)
distinguish rankability on a frozen index from the performance of a
trained encoder. Their dense capacity experiment does not guarantee
learnability on our sparse support. Test a single shared mapping,
not per-question solutions, and report in-sample movement separately
from any future out-of-sample ranking. Model selection on training
effects is forbidden.

## Representation and protection

Reuse mSlideOn and its pinned local implementation, eval SDPA, automatic
checkpoint precision, TF32 off, one process, no gradient through the
backbone. Reuse the prepared, original 512-token maximum payloads and
roles. Preserve model token top 32; use positive pooled scores, FP16
values, then stable descending truncation Q64/D192 (smaller ID on ties).
Check pooled values are already FP16-representable, as in the L3 probe.
Unused Q slots have zero weight. No change to existing IDs. For each key
use the normalized 128-vector at the maximum raw logit as in L2.75,
first on ties, and normalized dictionary row from the encoder and
lift. This is a token feature, not an attribution through the token mask.

Let $w$ be retained query weights, $h_i$ the token vector and $e_i$
the dictionary vector. Learn a shared 128 by 128 matrix $W$.
Use $a_i=e_i^T W h_i$ and multiply each weight by one plus
$a_i$ minus the original mass-weighted mean of $a$. Enforce spectral
norm at most 0.25 by clipping singular values after every optimizer
step. In exact arithmetic this preserves mass, membership and relative
multipliers within [0.5, 1.5]. Keep original FP16 posting inputs,
perform learning in FP64, and treat inferred FP64 queries as research
scores, not serving evidence. Report drift and changes in signs.

Test adding one penalty to each human or null objective with **no**
change to the lexical score, loss temperature or competitor sets:

$$
R(q) = \frac{1}{2}\frac{\|w'-w\|_2^2}{\|w\|_2^2}.
$$

By Cauchy-Schwarz this penalizes the squared worst-case absolute
change in semantic score over a unit Euclidean ball of documents, in
units of the original query norm. It also bounds the absolute change
for a particular document by its norm times the query displacement.
It does **not** guarantee top-k retention, model the density of nearby
competitors, or establish improvement on unjudged items. It requires
no scores from other documents and is zero at the baseline. Compare
the same updates without the penalty. Use the protected version for
the prespecified primary comparison, regardless of these fit results.

## Equal opportunity and stop rules

- First validate 32 (same features must survive readback) then 256
  fit questions only. Cache the fixed features once, never repeat
  successful encoding for another arm. No unrelated text. Reconstruct
  every five-document sparse dot from sorted IDs and compare against
  independent dense multiplication on retained postings. Query and
  document batches up to 8 rows; never split a document. No mixed
  role batch. Freeze the scale and temperature of L3.1a on these 256,
  on both channels centered by row; no additional 0.1 coefficient.
- Start every fit with zero weights and fresh Adam, LR 0.005,
  betas 0.9 / 0.999, epsilon 1e-8, no decay. Eight epochs, batch
  size 32. Use CPU FP64 for compact optimization, one thread, one
  seeded CPU generator per fit for epoch permutations, seeds 31011,
  31013, 31019. All 64 updates, no validation or stopping by loss.
  Use the complete five-input loss once per question. Compare coarse
  (no within-tier labels), blind, first, second, matched, both and
  independent noise in both protection settings, plus frozen. Only the
  specified signs enter each fit. No teacher yet. Persist every final
  matrix, including controls, and training trace hashes.
- Evaluate the original five only **after** fitting. Report the four
  grade-3 vs 2 strict comparisons (half ties) and four useful vs zero
  per question, cross-entropy-style training objectives, drift, gains
  and harms. The three shuffles are not independent evaluation data.
  Stop on nonfinite or empty outputs, wrong support, leakage, loss
  mismatch, missing arms, schedule mismatch, unsafe resources or
  receipt failure. If true labels cannot reduce their own mean fit
  loss or separate from independent signs on average in both branches,
  diagnose before any transfer readout. Do not claim generalization,
  scale to 2,048 training examples, or open development panels based
  on training movement.
- Separate feature and optimizer receipts, Rio GPU0 only for frozen
  feature extraction (at least 21 GiB free; no other compute processes),
  both phases under the shared L2/gpu0.lock. Require 16 GiB free RAM
  and disk at entry and during monitoring. Each job <=1,200 seconds
  elapsed, <=900 CPU seconds, 10 GiB process RSS, 20 GiB allocated GPU.
  One writer, nice 15. ClearML precheck or offline receipts. Verify all
  packages and input hashes, terminal checks, stored outputs and
  independent readback before admitting the next phase.
