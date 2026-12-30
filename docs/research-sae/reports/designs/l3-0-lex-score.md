# L3.0: one lexical channel for offline learning and full retrieval

Synthetic protocol only. No new results on real passages, no choice of
training route, no scoring of real documents. First verify d8803, d8804,
g3001 and j3002 and interpret the joint evidence. A real study also needs
a verified [TF cache](l3-0-lex-cache.md), independent matching inputs,
[split and score lock](l3-0-graded.md), scale calibration on TRAIN only,
an exposure audit and fixed compute. No change to any pinned evaluator.

## Hypothesis and rejection

A tiny training slate can reuse exactly the contributions it would see in
the full corpus, without scanning long posting lists or recomputing IDF
on the slate. For this check the fixed roots are the original TF rows:
no lexicon expansion, budget change or feature selection. Use independent
scalar counts and the [existing method](../../../../scripts/l2_bn_fit.py)
as references. Reject differences in any matched counts, work, lookup,
scores, zero behavior or tie handling. This checks a research channel,
not the plugin's parser, production quantization or latency.

- Same corpus size N, full uncut document lengths (zeros included),
  average length M, full IDF and coefficient on both paths. Use each
  matching query key once. Unknown keys contribute nothing. Weight:
  FP32(log((N + 1) / (DF + 0.5))) promoted to FP64 **before** scaling.
  Document impact: FP16(2.2 TF / (TF + 1.2 (0.25 + 0.75 length / M))),
  promoted to FP64. Fail on invalid, nonpositive rounded impacts.
- For the full-corpus reference, continue a single initialized FP64
  accumulator, semantic atoms first, lexical postings in ascending
  original column order. No separate shortlist. Compare against the
  [ordered evaluator](../../../../scripts/l3_reference_crosscheck.py).
  Verify zero exclusion, unjudged competitors and a tie through the
  [graded reader](../../../../scripts/l3_graded.py) beyond rank 1,000.
  Count full lexical visits as the sum of distinct matching DF. Do not
  call this training cost or measured query time.
- For displayed rows, binary search in the same sorted columns. Require
  exact equality to the full output on those rows with the same initial
  state. For [training](l3-0-slate.md), use lexical-only offsets from
  zero in the displayed order. These are constants in a differentiable
  objective; adding a pre-summed constant to a semantic score is **not**
  the evaluation contract. Do not infer bitwise equality of the training
  logits and the full ranking accumulator.
- Keep the source-ordinal mapping entirely on the preparation side.
  Bind positions by distinct encoded contents within a slate, not by
  ID sorting, annotation order or grade. Check all eight presentation
  tapes, source permutations and hidden-direction reversals. The learner
  gets only the masked view and detached numeric offsets. Before real use,
  lock the raw inputs and their bindings, including any information beyond
  the student's token window, across arms and seeds.
- Demand a counterexample to the five-document normalization shortcut;
  require 64 seeded synthetic corpus trials, including duplicate passages,
  absent keys, empty passages, term repetitions and permuted subsets.
  Neither a working scorer nor a synthetic reversal is a trained result.
