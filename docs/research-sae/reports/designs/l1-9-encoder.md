# L1.9: train the sparse encoder, not a reranker

Development experiment after L1.8. No new blind panel, production
migration or package. Freeze this protocol before any head fitting.
The frozen contextual cache may be prepared beforehand.

## Serving contract

SlideOn (L1.4 pinned weights) is frozen. A small trainable encoder
head changes a positive atom's impact by at most 25% before writing
an FP16 posting. Apply it independently to one query or one document.
There is no per-candidate input or persistent token sidecar. Use the
hidden state of the first winning token projected onto 48 fixed
directions, projected right-minus-left context out to distance two,
and peak share, local mass share, support count, position, impact and
role. This approximates local binding; it is not token-level MaxSim.

Use a single additive score over the whole evaluation catalog:
sparse dot + alpha * BM25. Use the same global alpha on every arm and
domain: 0.2 times the FIT median of semantic SD / BM25 SD over the
20 retrieved items, excluding zero spreads. No query-dependent score
calibration, semantic shortlist, test-time Qwen, student rescoring,
access to document features after retrieval, or alternate tie order.
Report standalone semantic scores too. Do not compare the resulting
numbers directly to L1.8, which started with a shortlist.
The reference is native Q64/D384 on the identical extracted catalog.
A secondary equal-cap Q32 test selects natural vs newly weighted top
32 at encoding, without expanding beyond the 64 available query IDs;
this is not learning an unconstrained vocabulary or a Q32-specific loss.

## Supervision

Only ESCI FIT rows 0:1536, each with 20 inherited L1.5 hard candidates.
Reuse frozen teacher scores, never infer them on evaluation examples.
Four query-disjoint folds predict standardized teacher margins from L
(L1.8 cheap features), ridge 0.01. The target R is the held-out
teacher score minus this prediction. Bootstrap and split by query,
never by pairs. Use human grades only where judged. Train a bounded
correction, not a replacement score, on centered within-query changes.
Use fixed FIT scale of 0.25 times the median semantic slate SD.
Equalize target variance on the active rows of each risk.

H: human-only; T: half human and half full teacher; R (primary):
half human and half residual teacher; N: same as R with residual
targets permuted within each query; A: same as R with the two hidden
sketches zeroed (origin statistics remain). No per-query teacher
or label features in the serving model. Three seeds 41/43/47, six
epochs, 64-query blocks, AdamW 0.002. Evaluate all seeds independently,
average metrics within query and bootstrap query means (4,000 draws).

## Decision

On the exposed ESCI catalog, require R minus native hybrid nDCG@10
>= 0.003, positive paired lower endpoint and all positive seeds;
R must beat H, T, N and A in mean. Require Recall@100 loss <= 0.002,
unchanged full-support posting IDs and list work, and no mean hybrid
loss on WANDS full-catalog transfer. Record means and p95 nominal
posting visits. Any Q32 findings are secondary. Do not substitute an
exploratory winner for a failed primary decision. New blind evidence
would be required before adoption.
