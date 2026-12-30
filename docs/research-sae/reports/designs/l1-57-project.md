# L1.57: split the projection gap from the prediction gap

L1.56 cannot establish specific teacher transfer. Before training a
larger shared head, measure the feasibility of representing the L1.55
teacher as one modified Q64 vector per query on fixed L1.50 postings.
This is an offline, privileged diagnostic, not a serving model.

Historical US small FIT only, block 1 then all. Use the original
L1.55 out-of-block coefficients and its finite teacher keys; no
targets from unscored keys. No ESCI preferences used as targets in
the projection itself. Candidate membership is privileged. Compare:

- in-slate reconstruction and cross-family reconstruction;
- signed unconstrained versus positive [0.5,2] ratios with FP16;
- shuffling the centered target residual among fitting rows only;
- base lexical, frozen and original teacher.

Let the 64 columns of X be the matching Q times D weights, s be the
baseline with L1.50, t the teacher. On fitting rows only, center X,
s and t and set y = t * norm(s)/norm(t) - s. Solve squared error
ridge on X for fractional changes with penalty .05 times the mean
nonzero-scale eigenvalue proxy (squared Frobenius norm divided by
the number of fitted rows minus one). If fewer than three examples,
or no scale/design, do not move. Clip after solving, not an optimal
box solver. Use the same direction for all scored rows of this fit.

For cross-family scoring assign each original proxy family a fixed
bucket 0..3 using seed 15701. For each comparison remove both buckets
from the fitting rows for that query. Use the same adjustment on both
items and the same bucket pair on both intents. Score each original
comparison once. This is not a unique query vector across buckets
and cannot be called a retrieval score. Report counts, linked
estimates and teacher preference agreement. Do not open other panels.

If in-slate fails on pooled and component dual, ordinary or net over
L1.50, inspect the representational limit; if it works but cross-family
fails, quantify the nonportable residual before learning it. No
promotion on this diagnostic even if both work.
