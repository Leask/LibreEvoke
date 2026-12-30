# L2.23a: learn the weaker side of a human intent reversal

[Series](l2-series.md) · [L1.84](../l1-84-opposite.zh.md) · [L1.86](../l1-86-event.zh.md) · [L1.197](../l1-197-backbone.zh.md) · [Roster](../l1-210-privatepairs.zh.md) · [Old action ceiling](../l1-260-decisionreach.zh.md) · [L2.10a](../l2-10a-shared.zh.md)

**Before scoring these examples with the new encoder.** New evidence relative to L2.21, independent of L2.22. Do not mine jointly popular candidates or ask a teacher to guess what two people would prefer. Use the exact original L1.210 TRAIN-only roster. This is not more independent confirmation. L1.84 found that direction alone was not enough; L1.86 learned a same/opposite event, not whether both signed human margins were positive. L1.197 updated the document side with lexical masking. Here the tied multilingual encoder changes both representations, with unmodified BM25. No ES teacher.

## Identity and outcome

404 JP and 314 ES historical episodes in stored order. Exactly two queries, one shared pair strictly ordered in opposite directions, four other strictly graded, non-shared comparisons (two per query) on eight additional products. Verify all grades against TRAIN, query signatures, IDs and family IDs across episodes and against both existing b01 FIT pools. No replacement or resplitting. No DEV, later tail or sealed data. Use titles up to 500 characters only. Use the existing b01 mixed scale, market-specific cap and FIT lexical background unchanged. No new calibration. Verify code replay at zero and matched scoring.

For each shared pair let x and y be the two raw hybrid score differences in the **same item order**, and s the sign of the first human preference. Signed margins are m = (s x, -s y). Put a = (m1 + m2)/2, b = (m1 - m2)/2. Then both human choices are strictly correct iff a > |b|. A query-independent product offset cancels in a but still affects the actual ranking. Directly minimize the loss of the weaker human side, not a sign classifier or a predicted intervention.

- Weak: softplus(-min(m1,m2)) = softplus(|b|-a); split the gradient equally at equality.
- Side: mean softplus(-m_i). Same two labels and four scores.
- Bind: softplus(-a). Pure interaction, insensitive to a common product preference.
- Sham: Weak with the JP orientation labels permuted once (seed 22301); both choices still opposite. Report the number changed.
- zero: untouched mSlideOn. Only Weak is a candidate.

## Procedure and stop

Train on the JP shared pairs only. Do not feed any private label or ES labels to the updates. One pass, batch of four episodes, 101 updates, cumulative projected gradients for last Wo and lift, same radii and seed as [L2.21](l2-21a-groups.md), linear schedule ending at the stated radii. Dynamic sparse support, no reranking, no per-market adaptation. Check finite, structurally valid scores on the initial 32 before proceeding. No selection by fit. Compute all JP fit, JP private transfer (queries shared), ES shared and ES private (different queries, products, market) with the final weights.

Primary ES double wins: both strictly positive; ties do not count. Also count double losses, net wins, half-credit side accuracy, binding direction, a, |b|, weak margin, private strict accuracy and exact win transitions. Paired episode bootstrap (4,096 draws, seed 22001). Require Weak to improve JP training double wins, ES double wins by >=.01 vs zero with lower 95% bound >0, positive ES point gains vs each control, positive ES net gain vs zero and at most .002 private accuracy loss vs zero in either market. Controls cannot rescue a failed test. If passed, require ordinary full FIT transfer, independent training seeds, costs and the series criteria separately. If failed, no extra epochs or smooth-min sweep. Check whether a or |b| or both moved and leave this particular objective. A negative or noisy result is not a proof that other intent data are useless.
