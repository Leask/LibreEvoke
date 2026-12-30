# L3.0: exact first-order replay for a complete hard sparse slate

2026-12-29 UTC. Locked before this experiment. [Exposure](../l3-0-blind.zh.md)
· [Anchor](l3-0-anchor.md) · [Student](../l3-0-coupled.zh.md)
· [Earlier GradCache work](../m1700-m1799/ii42-m1700-literature-native-positive-curriculum-report.md).

## Question

Can one full, partially disclosed ranking loss be differentiated with
only one encoder graph live at a time, without silently changing which
documents compete or leaking a hidden direction? This is an engineering
prerequisite, not an additional criterion for choosing training data.
No training, optimizer step, real query, model selection or evaluation.

Following [Gao et al., 2021, section 3](https://arxiv.org/pdf/2101.06983#page=3),
split at the **retained posting values** of every independent encoding.
Use one global loss on five logits. Replay each encoder with its exact
value adjoint and add all six contributions to the same parameters. A
no-grad cache must not change the score computation. Reject replay drift
in any compact ID or weight, even when no score changes. Require a
deterministic stateless encoder and unchanged weights. Do not claim
parity of higher derivatives or updates, different padding shapes, GPU
kernels, token ties across devices or support-changing auxiliary losses.

## Prespecified checks

- Synthetic shared differentiable encoder in float64, all four loss
  fields, masks and endpoint permutations. Compare to a direct dense
  scatter reference including signed fixed lexical offsets, repeated
  maxima, partial support and nonoverlap. Relative L2 error <= 1e-10
  with denominator max(1e-12, reference norm). Check hidden-direction
  invariance, visible sensitivity, disconnected/changed/malformed
  replays, and rejection of trainable offsets. Show by counterexample
  why computing two losses on separate pairs is not this operation.
- Frozen local mSlideOn and existing zero-up rank-4 adaptations to
  final Wo and lift. Same input pins and seed 33011 as the prior probe,
  native eval with gradients, unpadded single-item forwards, token k32,
  no internal cap, pooled FP16 then stable smaller-ID ties, Q64/D192.
  Direct and replay use identical single-item forwards. Decode the
  actual student byte format. Verify each against independently marked
  tokenizer calls. No source IDs, raw order or unused grades in the
  learner. Use the first two English/Chinese route questions from the
  authored triples, the same two endpoints, a second authored pair
  and an explicit unrelated document per question. First show only one
  direction; repeat with the hidden source sign inverted, then disclose
  both. Fixed toy lexical term 1/8 per distinct shared body token,
  not fitted BM25. Do not use or infer genuine human labels.
- Compare the first unreduced observed loss with direct backpropagation
  for each question. All compact keys and values must match exactly,
  scores and loss within 1e-10 absolute. All 11,264 gradient coordinates
  finite; combined relative L2 error <= 1e-5 and max absolute error
  <= 1e-5. Require nonzero gradients on both up matrices, identical
  entire public input and gradients under the hidden flip, and a
  detectable gradient change from revealing both on at least one case.
  Test 0.001 times the aggregate gradient as a detached linear step
  vector only; never write weights. No inference from gradient size
  to ranking improvement.
- Count encoder calls, peak simultaneity of retained encoder graphs
  and bytes of saved floating tensors per encoder call (including
  references, not physical peak memory). Report CPU times and peak RSS.
  Fail if the replay retains more than one graph or a partial gradient
  escapes an unsuccessful replay. Do not infer GPU speed or fit.
- Rio L3, same serialized supply lock, one idle core nice 15, offline,
  CUDA disabled. Require >=16 GiB disk and available RAM at start/end,
  CPU <150 s, wall <210 s, peak RSS <5 GiB. Parent checks incl. live
  d8803 and d8804. Preserve failures. No extra encoding of the real
  corpus, downloading, data partitioning, changes to any earlier run
  or access to reserved data. Advance only after the original reference
  gates, not on the strength of a preflight.
