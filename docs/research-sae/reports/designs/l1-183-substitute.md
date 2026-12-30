# L1.183: are multiple correct action labels jointly substitutable?

TRAIN complements only. Pilot excluding fold 0, then all five.
Rebuild L1.181 first-maximum fixed 25% proposals with half-slack
protection and the exact deterministic greedy assignment. Match
archived counts. For each active item d collect its assigned certified
rectangles. The other endpoint is stationary in each. Among the
protected first-maximum proposals for d, distinguish:

* union: any proposal that could repair a training rectangle;
* intersection: repairs every certified rectangle assigned to d
  without moving its other endpoint.

The singleton original action must be in the intersection. Never
treat the union as correct alternatives. Keep the active set fixed.
Enumerate actual FP16 sparse scores for all alternatives and compute
minimum componentwise margins over the Cartesian product of per-item
choices. Because each pair uses distinct items, the worst single
margin is attainable even when items are shared across comparisons.
Require all original positive sides and all certified sides to remain
positive for every combination of intersection choices. Count original
breaks and certificates not guaranteed by union, and separately report
collateral (uncertified) wins not forced under the intersection.
Replay one simultaneous non-original substitution wherever possible.

Count documents and links, not only choices. Only prioritize
multi-positive imitation on this fixed assignment if at least a
quarter of active items and at least ten certified linked groups admit
distinct substitutes in every complement. Otherwise test another
source of supervision, not further tuning of single-assignment labels.
No independent evaluation or stored action list.
