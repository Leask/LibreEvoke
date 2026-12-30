# L1.26: is there discrimination left in the same text?

The interval learner was willing to move but did not transfer. Before
any distillation, ask whether joint access to the title and question
actually helps on the same US small FIT examples. A positive result
would be privileged supervision, not a deployable solution.

Recreate L1.13 train catalog ordering with its original helper and
fingerprints (this reconstructs identities from small train, not a
new split). Select only FIT keys including the restored original
dual comparisons. No CAL/HOLD scoring, product search, L1.22 panels
or test labels. Use the offline pinned L1.8 Qwen3-Reranker-0.6B,
same prompt and yes-minus-no BF16 inference, no new tuning.
Check small block 1, finite scores, probe replay in reverse order,
max drift <= 0.75 logits, Pearson >= .995. Then score remaining
FIT keys in sealed chunks. Break no ties. One GPU, no service.

Compare frozen vs teacher on all 14,987 dual and 516,741 ordinary
preferences. Include conservative strict-to-tie sensitivity: require
each teacher margin > 0.25 logits. Compare score-only product
preference and randomized query assignment between the two intents
as falsification controls. Count strict saves, losses, ties and
missed opportunities. Use component macro, cluster macro, pooled,
largest-cluster exclusion and paired bootstrap. If both lower bounds
are positive for dual, outside and pooled gains are positive, and
ordinary lower bounds and pooled >= -0.50pp, investigate distillation
on training blocks only. If not, distinguish joint failure vs useful
complementary rescues. No access to a judge at inference.
