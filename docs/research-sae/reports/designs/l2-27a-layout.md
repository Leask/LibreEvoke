# L2.27a: batch layout as a negative control

[Series](l2-series.md) · [L2.15](../l2-15a-wins.zh.md) · [L2.25a](../l2-25a-bridge.zh.md) · [L2.26a](l2-26a-projector.md)

Before scoring layout contrasts. The mSlideOn b01 32-list batches and w1501 zero per-list batches have different stored sparse codes even without training. Which end changes actual rankings? Use the original JP historical A and B pools and human grades. No new inference, fitting, calibration, teacher, DEV, remainder, ES or sealed data. Reuse same exact dimensions, clipping, D348/Q64, lexical offsets and dense-independent b01 scales. Keep each target pool separate.

Cross the frozen query and document layouts in a 2 x 2 design. Start from w1501 per-list q and d; switch q, d or both to corresponding b01 codes. Verify per-list reference against vw1501; never choose a better layout. Report number of changed coordinates, changed supports and row counts; separate the average effect from turnover. Report original-list nDCG@10, strict preferences, known E@100 across the full fold, combined visits, absolute per-question changes, and signed paired query intervals on the pooled 398 questions (4096 replicates, 22001). Split the joint effect equally over swap orders to attribute the main effects, report interaction separately.

This is a sensitivity check, **not** an estimate of training variance, not proof of the source of numerical drift, and not a promotion test. If absolute mean nDCG movement for either single swap exceeds .001 or more than 1% of questions change any known E@100, require a second fixed layout for any future near-threshold improvement before scaling. Never compare a trained model to a zero from a different layout.
