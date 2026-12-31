# L4.20 student lock after j63

Guarded omniscient joint gains .04417/.03320/.02403; disjoint mean
.01983. This warrants a student. On a (41301) just 196 actions on 54/289
judged documents have guarded utility; 10,234 hurt own/net rank or
strict-pair/top-100 protection. Do not fit a binary "swap" flag to all
unjudged pairs.

- Rotate held:fit:calibration = a:fb:c, b:fc:a, c:fa:b. Fit rows only for
  documents with directional positive evidence in fit. Include all legal
  one-swaps of those documents. A zero target means no demonstrated value
  **on these requests**, not that the document is irrelevant.
- Three weighted classes: credit guarded min(own,net) if positive; charge
  max(-own,-net,.1 if a strict win or top-100 positive is lost,0);
  otherwise .1 mass on neutral. Utilities are sums over the fit requests.
  Balance class masses for optimization; undo balancing in log odds before
  comparing expected credit with expected harm. The .1 is a fixed training
  scale, not an exchange rate at evaluation. Calibration enforces hard
  guards. No gain for demoting unjudged items alone.
- Frozen document geometry from L4.19. Dropped and incoming features, their
  relations to the two retained keys, mutual relation, and change of prior.
  One small 32-hidden SiLU network per fold/head, AdamW .003, 120 full
  steps, no checkpoint selection. No atom IDs, group IDs, query inputs,
  ranks, labels, visits or flags for membership in a fit set as features.
- Compare the best predicted swap per document forced (stress), positive
  expected margin alone, and conflict control on positive proposals:
  exclude known fit harm/extra work, greedily serialize shared changed
  fit requests and signed old/new atoms by descending odds. Same policy
  over the entire library. Compare a uniform legal action on the same
  documents as the positive policy. Also evaluate the top 1% by predicted
  odds as a fixed coverage diagnostic even if everything abstains.
- Primary: on the conflict-controlled path choose a minimum odds of 1, 2,
  4, or 8 independently per head using joint calibration gain. Require
  strict improvement, no new lost S pair, no top-100 positive exit, no
  total or p95 increase. Prefer higher cutoff for ties. No qualifying
  candidate means identity. Save decisions before held-panel readout.
  Empty policies are not successful predictors. Report oracle overlap,
  harms, interference, costs and fixed E alongside the primary.
