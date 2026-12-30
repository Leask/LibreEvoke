# L1.24: common matches versus repeated terms

Historical FIT only. No further panels. Use L1.23's exact score pairs,
block 1 smoke first, then all five linked blocks. A word present in
both products contributes zero to a binary margin, even if one repeats
it or has a shorter description. Is that invariance useful? A new
word, posting, privileged query or online reranker is not permitted.

Fix the query IDF, semantic code and base alpha. Replace each BM25
document weight t with a*t + b*1[t>0]. Fit nonnegative a,b (each at
most four) by minimizing a component-balanced joint smooth worst-side
loss with ordinary preference retention. Use log(1 + sum exp(-m/.02))
over one or two sides, weights .75 dual, .25 ordinary, plus .001
times squared deviation of a+b from one. Initialize split evenly.
No sweep. Report all coefficients, wins, harms and shared bias.

Compare with frozen, presence only at fixed alpha, and two one-channel
fits with identical supervision and loss (BM25 alone or presence
alone). Negative control: shuffle document weights across terms
within each document before fitting the same two channels. Also
report semantic-only. Use the same training folds, solver and cap.
A learned mixture needs material separation from both one-channel
fits, not just frozen. Selection of a corner is a result about that
single feature, not mixture learning. Report component, cluster,
outside-largest and pooled changes. Require both paired 95% lower
bounds above zero vs frozen, positive pooled and outside, ordinary
retention (both lower bounds and pooled >= -0.50pp), positive
separation from cheap controls and negative control, before spending
new confirmation data. No tuning on retained panels.
