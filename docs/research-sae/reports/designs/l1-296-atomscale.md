# L1.296: transfer one supervised document impact curve

Stop searching for per-query moves on old TRAIN probes. Learn one
document transform from ordinary graded TRAIN lists at ES and another
independently at JP. Freeze BOTH before cross-scoring. No reversal
labels, cross-market moments, ranking outcomes or target gradients
enter a fit. Use only previously opened TRAIN lists and episodes,
not US FIT or L1.22. Run a deterministic pilot (32 lists, 16 episodes
per market), repeat its fit and evaluation before scaling to 2,048
lists and 314 ES / 404 JP episodes. Do not tune any arm or threshold.

For each positive stored weight x of atom j, compute u=x/(x+mu_j).
Estimate mu_j from positive document weights on source slates only,
with eight pseudo-observations at the overall positive mean. Center
u by its weight-proportional document mean to get z. Emit x*(1+t*z),
round once to positive FP16, keep support, Q64 and BM25 fixed. Before
rounding, mass is preserved and each factor lies in [0.5,1.5]. Without
centering, changing score scale could substitute for learning ranks.
A common t applies to all documents, atoms and lexical settings.
Contrast global mu instead, log-smoothed document frequency alone,
shuffled mu within binary DF bands, constant semantic rescaling,
the exact opposite coefficient and unchanged. Each fitted arm has
one coefficient. No target product, other query or reranker at search.

Fit in float64 before rounding. Use all strictly ordered pairs in
each source list; equal list mass, equal comparison mass within list.
Average the four fixed hybrid conditions from L1.264 (word and
bigram with two half-based scales each). Divide all signed margins
by the common unmodified weighted RMS. Minimize weighted logistic
loss plus .01*t^2/2 by monotone derivative on [-.5,.5]. Compare
actual FP16 rankings, not this objective. Measure full-list strict
accuracy and nDCG@10 with established stable ties and grade gains.
Undefined per-list metrics make no difference. Use L1.293 paired
margins and count strict dual wins W, net wins P and correct private
comparisons V. Report actual relative mass rounding and support.

Development gate: per destination, mean full-list accuracy and nDCG
over conditions must both improve on unchanged and at least match
every control. Summed W and P must both beat unchanged and every
control, and summed V must not decrease vs unchanged. These sums
are sensitivity summaries, not independent replicates. No cell
selection. If general list scores improve but not dual rankings,
isolate change in query contrast vs common product preference
before any further fitting. If ordinary ranking fails as well, test
whether the fitted pressure survives rounding and inspect score
scale before deciding which representation to retire.
