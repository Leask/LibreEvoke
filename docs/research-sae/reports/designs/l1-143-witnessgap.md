# L1.143: can a frozen title witness supply missing corrections?

Only the two L1.131 development banks. No new judgments, protected
families, student updates, serving features, or retrieval claims.
Replay the verified L1.26 Qwen revision, prompt and yes-minus-no
BF16 evaluation on each roster query and its eight L1.132 titles.
Use blocks of 32 questions, internal batch size 64, roster order
after length sorting. Pilot one block per bank with the L1.26 reverse
batch stability check on its first 128 rows. Require exact pilot replay
in the full pass. Seal only numeric scores and fingerprints.

For each of the five frozen historical transforms, use L1.142's matched
pairs and the same rank-cell and raw/relative gap nuisance regressors.
Replace the eight extra columns with just the signed title logit
difference, higher incumbent rank minus lower. Fit the conditional
diagnostic on source, compare on target. Reproduce the prior gap-only
AUC and populations. Apply the same joint-vs-three-controls rule and
whole-question deletion. Require a positive coefficient on the logit
in both sources. This is not a serving model.

Separately fit the L1.55 nonnegative logistic mixture on the 512
human-oriented source margins with equal mass, source RMS and the
same penalty. Apply the two fixed coefficients to target document
scores without slate normalization. Compare the incumbent headed soft
grid, witness alone and mixture. Count strict recoveries, damage and ties.
Average strict accuracy within each question, then across questions;
evaluate stable nDCG@3 as in L1.139. Include every comparable question
and report the disjoint subset outside the original selected questions.
Do not add the matched pairs a second time.

For proceeding to a correction-only distillation pilot require the
conditional rule above and mixture better than incumbent in strict
accuracy even deleting any one target question, no loss in nDCG@3
on all comparable questions, and nonnegative strict accuracy delta
outside selection. Require both transfers on all five transforms.
Report exceptions; never pick a favorable fold. These are dependent
development diagnostics, not independent replications.
