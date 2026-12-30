# L2.4a: direct supervision from off-list competitors

Locked after [g01](../l2-3e-isolation.zh.md) and [the frozen pool](../l2-3bc-cost.zh.md), before mining or seeing any effect of this intervention. JP exposed TRAIN mechanism only. Do not continue short-slate loss sweeps. The new question is whether matching **relative scores among additional titles** changes which known exact matches survive competition from other lists, without sacrificing judged order.

## Why this is a different experiment

[c01](../l2-2-mechanism.zh.md) distilled within human ties. [s01](../l2-3a-angle.zh.md) only changed weights on existing strict pairs. Neither introduced a single new competitor. [L1.31](../l1-31-dense.zh.md) evaluated WeMM on a different, bidirectional panel. [L1.308](../l1-308-repeatspace.zh.md) showed large residual directions beyond hand-designed features. [NG-0086](../ng0001-ng0099/ng0086-evaluation-results.zh.md) recovered an unstable prior student with scale gradients but that is not evidence of a better sparse frontier. [NG-0088](../ng0001-ng0099/ng0088-terminal-review.zh.md) motivates a separate work gate.

[Margin-MSE](https://arxiv.org/pdf/2010.02666) motivates relative supervision across architectures. [SPLADE-v3 §§2.1–2.3](https://arxiv.org/pdf/2403.06789) mixes top and deeper mined items and studies losses targeting different ranking behavior. [TAS-B](https://arxiv.org/abs/2104.06967) separates sampling from changing model capacity. None establishes relevance of an unjudged product in this task. No sampling of unknowns as labeled negatives; no new live candidate routing.

## Bank, fixed before training

Use all 199 strict queries in the original c01 order. For each, explicitly exclude **every** retained title in its own list. Reference titles are all remaining JP FIT titles of x01 (25,865 before exclusion); no DEV. Use b01 BM25, raw frozen Q64/D348, w01 pure cosine. Take four distinct titles per channel, interleaving one at a time in order lexical, sparse, dense, skipping already chosen IDs. Resolve score ties by ascending original FIT row, record tie counts and zero scores. Add four uniform random titles without replacement from the remainder. Use one NumPy default_rng(24001) for these random draws in query order. Fix bank and record hashes. Check within-list reconstructions, no own-title leakage, no duplicates, finite, 199 × 16. No ID or text in repository receipts. If fewer than 128 lists have nontrivial centered target-minus-initial discrepancy (RMS > 1e-4), stop. Do not tune the bank.

## Training contrast

Keep C and zero. Seed 22021, trained query rows, 50 steps, microbatch layout of judged texts, human loss, both dynamic adapters, lexical coefficients and code budgets unchanged. Extra 16 titles per query form one extra document batch, gradients both sides. No additional human labels. Teacher t = w01 dense_mix, student z = deployed hybrid, each with their own frozen FIT calibration. h removes the average over the 16 titles. Record z0 on the *exact* additional training layout to exclude batch artifacts from the control. Train:

- Real: raw human loss + mean((h(z) - h(t))²) / 2.
- Permuted: same but target h(z0) + shuffle(h(t - z0)), permute within each four-item source in selection order by query with separate default_rng(24002). It preserves the initial residual norm and per-source bias but disrupts identities. Require at least 128 rows changed and log cosine. The control retains source-level signal, not a fully random teacher.
- Anchor: same but target h(z0), to test regularization from replay alone. First update must equal C. Log raw human and auxiliary losses separately. All paired arms see exactly the same extra texts. No checkpoint search.

For m items, mean(h(z−t)²) = sum over i<j of ((zi−zj)−(ti−tj))² / m². No query intercept or class target. The loss matches cross-title score differences offline, not a direction to downrank every unknown. Never give a teacher a direct override of a human strict pair. Student scores remain single-pass BM25 plus sparse dot.

## Evaluation and decision

On the same exposed JP DEV use each of the 512 queries against **all 8,308 DEV titles** with the fixed FIT-only lexical DF/length statistics, including DF zero. Keep unknown-as-unknown, fractional ties at cutoff and known E coverage per query with at least one E. Verify replay of within-list scores for each arm, including recovered C weights, plus lexical, pure sparse, dense and dense_mix. Report nDCG@10 and strict accuracy on judged lists separately, pooled known E coverage@100, judged irrelevant and unknown mass at 10/100, actual combined postings and mean/p95 DF work. Do not call coverage full recall. Report paired 95% query bootstrap, seed 22001 and 4,096 draws. All arms required.

Allow an independent training-seed mechanism replay only if Real coverage gain >= .002 vs **each** of frozen, C, Permuted, Anchor; lower bound > 0 vs C; judged list nDCG and strict accuracy changes >= −.002 vs both C and frozen, and ratios of combined posting count, mean and p95 work <= 1.02 vs frozen. Otherwise no scaling. If identities fail against Permuted, retire the direct residual branch rather than tuning the coefficient. If pooled gain trades off judged order, diagnose which anchors moved. If both fail and coverage is adequate, consider changing the representation rather than another loss. No use of sealed evaluation, no cost or breakthrough claim.
