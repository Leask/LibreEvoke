# L3.0: does two-sided truncation hide a ranking gradient?

[Series](l2-series.md) · [Direct adapters](../l2-2-mechanism.zh.md) ·
[Query exchange](../l2-5a-cut.zh.md) · [Legal query actions](l3-0-query-actions.md)

Engineering preflight locked 2026-12-29 UTC while d8803 is active. No
benchmark data, topic retrieval, parameter update, student selection, or
teacher run. No change to L2.88 or the prerequisites for real training.
Use invented strings only. Do not infer prevalence from these strings.

## Motivation

[LightOn's training description](https://huggingface.co/blog/lightonai/slideon-mslideon)
uses six nested query/document caps for mSlideOn (128 or 256, crossed
with 512, 1024 or 2048). This is not the same as Q64/D192. In particular,
the small English budgets in the same report are not the multilingual
budgets. [Top-k self-distillation](https://arxiv.org/abs/2112.09628)
is a relevant control, not evidence that pushing wide scores through a
tight serving budget preserves the useful keys.

[L2.2](../l2-2-mechanism.zh.md) already differentiated through shared
last-block and lift adapters with dynamic hard pruning at Q64/D348.
L2.5a trained query-only exchange signals; [L2.52](../l2-52-partner.zh.md)
made an English query-side relaxation with D192 frozen. Two simultaneous
changes on the **same** query side in L3.0 are not two endpoints.
Do not repeat those experiments or assume that more weight on the same
latent already in the top-k would recover an absent overlap.

## A restricted question

Can a positive key in the **pooled native** reserve on both sides
receive an identifiable joint selection signal from a pair's compact
hybrid score? This is a probe of the gradient path only. Hard cut keeps
the highest rounded weights and breaks ties by smaller key. Compare the
first 64 vs 128 and 192 vs 512 postings from identical unpruned outputs.
Retain the original token k=32. Do not conflate token selection with
sequence pruning. On CPU use the pinned native eval path, both FP16
boundaries and full-precision head arithmetic, not training mode or CPU
BF16 autocast. Treat CPU/GPU parity as unverified.

Take an ordered artificial pair with lexical offsets fixed independently
of semantic scores. For each of the next 64 query keys, consider a move
only if the key is positive, absent from both compact documents and
present in at least one document's next 320 positive slots. Within a
document permit the move only if its own reserve contains the key.
A move replaces the last retained key and inherits exactly its weight.
This preserves count and weight multiset, not DF, work or latency.

For a candidate j, donor keys u, v and donor weights a, b, let x, y
be binary query/document action indicators. On the compact dot product
the exact score change for one document is

$$
xa(d_j-d_u) + yb(q_j-q_v) + xyab(1 + \mathbf{1}_{u=v}).
$$

The mixed term is not the nonlinearity of a ranking loss. Use a common
query action and two document actions, enumerate all eight states, and
compare to dropping **only** the mixed score term before the same loss.
The latter is an algebraic control, not a realizable set of rankings.
Use independent move probabilities r/(r+c), with r the reserve weight
and c the donor weight. Illegal moves have probability zero. Apply
softplus to the lower minus higher score, including the fixed lexical
offset. Hold action scores fixed in this auxiliary backward pass;
differentiate the probabilities, not the arg-sort or the rounded
selection rule. Average over the 64 proposed keys with zeros for absent
or illegal actions. Also report compact alone, query only, documents
only, joint and the additive control. A pair is not a global choice of
weights, nor is this risk the hard deployment objective.

## Checks and decisions

- First enumerate small cases against explicitly rewritten dense rows.
  Check duplicate donors, inactive/short supports, FP16 ties, negative
  lexical margins, symmetry, finite differences with fixed action scores,
  support mass, exact additivity of score changes and a strict example
  where only the joint move improves. Reject any discrepancy.
- Then run eight fixed invented triples in order, first two as smoke.
  No replacement or regeneration. Seed 33011. Lexical score difference
  alternates +0.125 / -0.125; no score normalization or tuned weight.
  Use the pinned mSlideOn checkpoint, marked right-padded inputs,
  rank-4 adapters at the last Wo and head lift, initialized to identity
  as in L2.2. Check compact outputs vs independent stable CPU cuts,
  gradient at the dropped coordinates, and finite gradients reaching
  both adapter matrices with nonzero initialization derivative. Report
  all zero-signal cases. No optimizer, dropout, raw outputs or updates.
- Zero eligible keys or no nonzero difference from the additive control
  at either adapter path is a stop for this probe, not license to pick
  examples. If signal exists it proves only a wiring property. Do not
  enable a training arm unless the verified L2.88 and j3002 results
  justify support changes **and** a fresh TRAIN supply and DF check
  finds portable joint opportunities. Keep the simple fixed/dynamic
  direct controls, matched wide-budget training, and held-out replay.
- Rio single idle CPU, nice 15, protected by L3 supply.lock, original
  GPU job uninterrupted. CUDA hidden, no new downloads, bytecode or
  shared cache writes. Check at least 16 GiB RAM and disk available;
  CPU <= 180 s, elapsed <= 240 s, peak RSS <= 8 GiB. Abort on changed
  pins, busy locks or stop markers. Preserve failure evidence and
  aggregate receipts only. No new serving code, weights, scheduler,
  git push or exposure to sealed inputs.
