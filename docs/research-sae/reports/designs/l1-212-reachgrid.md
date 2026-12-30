# L1.212: reachable errors versus direction errors

Post-L1.211 TRAIN diagnosis, not a new ranking system. Use all frozen
episodes without changing the roster, mass cap, FP16 grid or signs.
Smoke on the first 16 episodes per market, then verify the prefix
and the original L1.211 counts.

For each side, can a move turn a non-win into a strict win on the
shared target? Count the following nested sets, always allowing
identity. Combine both sides only within their own episode.

1. Grid: knowing the target, choose any valid move in the L1.207
   symmetric integer grid with at most the L1.211 movement. This is
   a ceiling for these moves, not for all FP16 changes.
2. Four: choose either sign of either combined-source direction.
3. Line: choose the human direction or its full reflection.
4. Keep: take the human step only if it repairs the side.

Also ask whether the union of single-source rays and their negatives
adds reach beyond Four. Do not claim this union nests inside Four.
Report actual human repairs and losses at original movement separately.
Record all double-win repairs, not just single-side correctness. A
ceiling can use the target and can keep the best outcome per query;
it cannot be used to select an action or label for a held student.

For each market partition grid-repairable double wins into the three
successive gaps and Keep repairs. If Four misses over half in both
markets, test which part of attainable movement is missing, rather
than training a sign selector on these rays. Otherwise distinguish
the lost directions from harm to old wins. No action on sealed data.
