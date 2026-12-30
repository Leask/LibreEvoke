# L2.38: is there an order-sensitive teacher advantage on English titles?

[L2.37](../l2-37a-supply.zh.md) failed the support gate for the proposed matched-exposure training experiment. Do not run that study or change any prefix. This is instead a **frozen** candidate and input intervention, no adapter fitting, no optimizers. [L2.0/1](../l2-01-screen.zh.md) only tested ES and JP. [L2.9](../l2-9a-prior.zh.md) displaced entire queries; displacing the words also changes all lexical evidence. Ask if a teacher advantage survives removing word order while preserving the lexical bag. This is a directional diagnostic of sensitivity to order or unnatural inputs, not causal evidence of syntax comprehension.

## Inputs and invariants

Use only the first 2,048 **training** rows in the original i3701 and j3701 order, after the 1,024 readout. Do not score or inspect the readout. Keep every flat and unchanged example. Retain original title[:500] and exactly the locked product ordering. Reverse the sequence of maximal non-whitespace chunks preserving whitespace slots. Require an involution, unchanged multiset of casefolded word tokens, normalized L1.3 signature and identical lexical scores. No numeric normalization or post-hoc truncation. Report unchanged queries. No negative labels for unjudged pairs.

Run on Rio GPU0 with L2.0/1 checkpoints and inference path: SlideOn and mSlideOn native, FP16 Q64/D384, Qwen3-Reranker-0.6B (offline only). Each sees original and reversed queries with the same titles. Also score blank-query Qwen to measure available product-only signal. Use a lexical control on retained titles (casefolded word BM25, unique query terms, k1 1.2, b .75, IDF log((N+1)/(df+.5))). No lexical tuning. Do not compare absolute scores with JP.

Progress 32 → 256 → 2,048 in contiguous immutable blocks of 32, verify exact ordered pilot replay from storage, nonempty codes, role and label alignment, finite scores and nondegenerate outputs. Stop on failure. No selection at intermediate sizes. Use all 2,048 for the final decision. Score tie-averaged nDCG@10 (including zero if no positive), strict pair win fraction for informative rows and estimated posting visits. No full-corpus, latency, cost or student-training claims.

## Locked decisions

- Does the teacher beat blank, both compact encoders and lexical on original queries? Require paired query-bootstrap nDCG lower bound above zero for **each**, and a gain of .005 or more over both compact systems. This clears only a preliminary source check.
- Within each query, measure (teacher original − reversed) − (compact original − reversed), separately for each compact encoder. If teacher passes and **both** interactions exceed .002 with positive lower bounds plus positive raw teacher sensitivity lower bound, pursue order-conditioned supervision. Otherwise stop that hypothesis. Also report the residual reversed-query teacher advantages, changes in strict accuracy and unchanged-query drift. A reversed string is not a naturally labeled paraphrase.
- Use seed 23801, 4,096 paired bootstrap samples with two-sided percentile 95% intervals. Do not resample products independently. No freedom to swap the English or multilingual control, select a query subset, acquire new data, or make a promotion claim. These diagnostics do not qualify for confirmation.
