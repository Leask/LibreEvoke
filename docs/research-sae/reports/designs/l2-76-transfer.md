# L2.76: can a fixed local readout leave Bengali?

[Series](l2-series.md) · [Source gate](../l2-75-projection.zh.md) ·
[Protocol](l2-75-projection.md) · [Guard](l2-75-fit.md) ·
[Target previously proposed but not opened](l2-73-depth.md)

## Fit once, before the first target fetch

A contextual token and the atom it activates might share a ranking
direction across scripts. The alternative is local calibration to
Bengali. Only Token may advance. Do not use any target topic, text,
judgment, model output or language-specific adjustment for fitting.
After the L2.75 source gate, rerun its exact objective on all 531 FIT
queries as one batch. No fold selection or ensemble. Use the archived
3,530-document supervision bank, 5,113 strict pairs, top 32 other
passages per query (verify L2.73 IDs), original article-safe mismatch
and fixed WeMM similarities. Freeze all matrices and hashes. Require
nonincreased training human loss for all, strictly better human loss
and true alignment than frozen for Token, and greater true alignment
than Wrong. A failure cancels target access. Preserve the seven paths
including the two extra human anchors. No re-fit.

## One prospective transfer pilot, not confirmation

Lock the reader, scoring code, weights and tests before downloading.
Only [MIRACL](https://github.com/project-miracl/miracl) Hindi TRAIN
(1,169 topics, 11,668 judgments) and its entire 506,264-passage corpus.
Pin the [topics and qrels](https://huggingface.co/datasets/miracl/miracl)
at 5be20db9509754dadad47689368639fcec739c00, both
[passage shards](https://huggingface.co/datasets/miracl/miracl-corpus)
at d921ec7e349ce0d28daf30b2da9da5ee698bef0d, lengths and file
identities. Never access dev, test, other target languages, Bengali
readout or historical seals. Audit normalized exact overlap of all
target questions and judged nonempty bodies with FIT questions and
the source supervision bank, respectively. Stop on any overlap;
report normalized title collisions separately. This cannot detect
translation, pretraining overlap or guarantee domain independence.

Use the frozen mSlideOn revision, prompts, token limits, FP16 Q64
and D192, Bengali BM25 implementation, title-newline-text, and
j6613 alpha 0.0009079402016867726. No target calibration. One query
forward supplies both Q64 and valid token states. Preserve all
nonzero keys even on short rows. No alteration of documents; same
five L2.75 readers, plus Hybrid, Semantic and Lexical. Score as in
L2.75 with FP64 student arithmetic, combined lexical coefficient
rounded to FP32. Check 32, 256 and all inputs, check first 32 full
sorts per arm, disclose cost separately. Full retrieval, all topics,
positive scores only, expected ties, binary nDCG@10 and Recall@100
(zero if no positives), judged coverage and strict preference where
defined. Don't inspect outcomes before all arms finish.

Use L2.73's normalized query bootstrap, 4,096 draws, seed 27301,
paired percentile 95% intervals. Also report sensitivity using
connected groups via shared judged pages, normalized nonempty
titles, bodies or questions. Require at least 30 groups. Require
Token nDCG gain >=.005 over both Hybrid and Semantic, >=.002 over
Human, Wrong, Mean and Scramble (the previous control Final was
for a retired model, not this one); all six paired lower bounds
positive, recall lower bounds >=-.002. Require both cluster methods
to agree on passing. All trained arms must have identical per-query
posting visits to Hybrid. Report uncertainty and the baseline
differences even on failure. No target-specific reruns, relabeling
or dropping difficult rows. Pass permits a different-domain study;
failure retires this fixed transfer recipe. Neither outcome measures
strong dense, latency, production readiness or a cost win.
