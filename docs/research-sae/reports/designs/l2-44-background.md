# L2.44: does the rest of the corpus change what the encoder learns?

[Contract](l2-series.md) · [Teacher gate](l2-42a-frontier.md) · [Previous word selection](../l2-40a-addition.zh.md) · [Previous addressing](../l2-41a-route.zh.md)

## Prediction locked before teacher readout

A change to a query key changes the scores of **every** document on that
list. On fixed posts, compare the gradient for a positive chosen uniformly
from the known positive set P, under either a restricted or a global choice
model. This is supervised retrieval with incomplete observations. It does not
turn unjudged papers into known negatives. They do receive downward probability
pressure, including possible false negatives; see [pooling bias](https://arxiv.org/abs/2209.05072).
No claim of unbiased relevance inference, no sampling propensity assumptions.

For weights w, document posting matrix D (semantic and lexical columns),
s = Dw, and training-only temperature T, the gradient in weight space is

$$
\nabla_w L_C= D^\top (p_C-u_P)/T,\qquad
p_C(d)=\frac{\mathbf 1[d\in C]\exp(s_d/T)}
{\sum_{j\in C}\exp(s_j/T)}.
$$

This predicts a distinctive benefit only if the exact background improves
held-component retrieval over **the same head and labels** with the smaller
denominator. Learning the denominator is not itself a goal: if restricted
training is as good, don't pay for a larger one. Earlier experiments: [M109](../m0100-m0199/sae-m109-diffsae-aligned-training-results-report.md)
used bounded candidates; [L2.35](../l2-35a-depth.zh.md) used a teacher smooth
rank target. [SPARSEUP](https://arxiv.org/html/2611.09680v1) motivates testing
contrastive learning at served sparsity, not a prediction about this corpus.

## Fixed input and engineering preflight

- Only 3,096 old FiQA FIT rows (3,095 components). Same f3901, b4101,
  m3901, k4002, f4201. No FiQA readout, test, fresh bank or online reranker.
  D192 FP16 semantic values, existing full lexical rows. Fixed query keys:
  b4101 SemanticCap plus all words. Every arm has All's visits, no budget
  or latency win can be claimed here. Do not reselect keys at inference.
- Context: replay only FIT through the pinned SlideOn query path,
  no truncation. For each semantic key use its **frozen** one-based f3901
  winning token to index the original token sequence; reuse k4002 word
  averages. Check the prompt, valid token counts, row identities, finiteness,
  sparse cosine min >= .90, mean >= .99. Require agreement of at least
  98% of frozen semantic key owners with replay (missing key is disagreement).
  Keep compact token sequences, not duplicate per-key hidden states.
- Compare exact full and indexed gradients against direct dense CPU autograd
  on synthetic cases, and against independent SciPy CPU forward and adjoint
  on real 32-row smoke before training. Grow to 256 rows to test numerics;
  no fitting-dependent switches. CUDA FP32 without TF32, 1 CPU thread.
  Capture any mismatches or aborts in separate immutable run directories.

## One mechanism test

- Same component fold map as L2.40b (sorted connected groups modulo five).
  All rows predicted once out of fold. No tuning from any fold, no per-fold
  arm selection. One feasibility seed 24401. Train 5 passes with AdamW,
  lr .003, weight decay .01, gradient norm cap 1, batch 64 in a seeded
  epoch-specific order shared across arms. Final iterate only.
- One shared pointwise residual head: statistics from l2_keepprice.feature_set
  (15 columns z-scored on training keys only, SD floor 1e-4, clip 5),
  unit-length token context times sqrt(768) projected to 16 via a bias-free
  linear map; concatenate, linear 16, SiLU, zero-initialized linear 1.
  Semantic key multiplier 1 + 0.5 tanh(z) normalized back to the original
  total semantic weight. Lexical multiplier sigmoid(z) on m3901 alpha.
  Report the untrained 0.5 lexical initialization too. Only query weights
  learned; same frozen support, no document access at prediction.
- T = max(0.05 s1, (s1 - s100) / log(100)) from the initial student's
  **training** scores; fixed across arms and epochs. Compare **Local**
  (f4201 union plus all known positives for training only), **Global**
  (all 57,600 alternatives including every known positive), and **Shuffled**
  (Global with independently permuted token vectors within each question
  and channel, fixed seed 24402). Same observed target in all three.
  Only if L2.42a passes both receipts, further compare **Distilled** =
  Global + conditional cross-entropy on the original unaugmented frontier,
  using softmax of teacher logits standardized within frontier (SD floor
  1e-4), student logits s/T, equal query weighting. Include **Blank** =
  identical, empty-query teacher. No student feature or candidate comes
  from a teacher score. All teachers restricted to the training fold.
- Independently score held-fold queries on the entire corpus in FP64
  using the learned FP32 key weights, with existing tie conventions. Report
  baseline All, Anchor, Q64/D192 and full unpruned Q64/D384 hybrid. Verify
  original frozen scores from scratch. Paired component bootstrap, 4096
  draws, seed 23901. Report nDCG@10 and R@100. Require gain >= .005 over
  Anchor, Q64/D192 and D384 hybrid with 95% lower > 0 for each and recall
  lower >= -.002 to justify replication. For evidence of a background
  effect require Global minus Local nDCG lower > 0, for context Global
  minus Shuffled, for teacher Distilled minus both Global and Blank. A
  gate is not independent confirmation; cross-fit intervals describe fixed
  predictions, not retraining. No comparison against the withdrawn readout.
  If no candidate clears the controls, do not sweep weights or temperatures.
