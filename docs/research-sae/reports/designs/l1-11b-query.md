# L1.11b: query-only distillation feasibility

Exploratory follow-up after L1.11, not blind replication. Freeze before
building FIT oracles. Do not read HOLD margins, mine CAL targets, run an
online reranker, modify documents or change alpha. Read fixed Q64/D384 and
the L1.11 coefficient. Only use FIT labels in the query teacher. The
teacher uses one joint LP per query from l111_reach, not a model at serving.

For each oriented row define x = q * (d+ - d-), p = x / ||x||_1,
with p zero when the denominator is zero. u is the bounded teacher change
from the LP. Student v is L1.9's existing head multiplier minus 1.
Equal weight per component, then per rectangle and orientation.

- P, primary: minimize (p dot (v - u))^2. Only the response matters.
- D: minimize sum_i |p_i| (v_i - u_i)^2. A diagonal upper bound on P.
- N: P after one random sign per query applied to u, RNG 11105.
- R: radial query-only least-squares projection of P, requantized.

Three seeds 41/43/47, full batch 64 AdamW steps at 0.002, no selection.
Report FIT oracle FP16, FIT/CAL students and CAL paired component intervals.
Require at least +0.005 joint accuracy on CAL vs base, a positive lower
95% endpoint vs base, N and R, and positive net correct changes among
strict channel agreements. Otherwise stop here. If positive, require a
fresh confirmation before any promotion. No external test in this screen.
