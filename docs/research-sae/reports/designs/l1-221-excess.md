# L1.221: excess coactivation at fixed marginal frequency

L1.220 found unequal stability of the coactivation coefficient. Test
a change to that column only. Use the same ES/JP TRAIN episodes,
leave both sides out of bank lookups at fit, and apply each model
to the opposite market independently. No slate or target statistics
at encoding. Do not mix the two banks, labels or tune thresholds.

For a slot, let x indicate its presence across N source rows, f the
sum of x, h the count of *other* query slots on each row. Under a
uniform choice of f distinct positions conditional on h, the dot
product x.h has mean f mean(h) and variance f(N-f) var(h)/(N-1)
with population variance. Replace raw coactivation by the standardized
residual (zero for zero variance), then the same within-query midrank
and weighted centering. This is an encoding reference, not a p-value
or an assumption that rows are exchangeable in real markets.

Control: shift x only by floor(number of pairs / 2) complete pairs
on the retained rows, preserving both margins. Also fit the new basis
with the same balanced sign flip. Replay all L1.217 arms including
raw coactivation, frequency only, strength, and both action reversals.
Keep the reflected joint objective, optimization, exact grid and costs.
Pilot the same prefix of 32 episodes per site before full fitting.

Require W and P strictly higher than every control and private accuracy
at least identity in both directions. Do not advance to fresh validation
or call a better intermediate score generalization. Compare training and
opposite-market slot-frequency vs coactivation correlation to see if
the control actually changes the feature. If this change fails, isolate
whether disrupted marginal frequency or learned residual ordering matters
before increasing model capacity.
