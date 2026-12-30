# L1.215: a target-blind local source selector

Use the same 718 L1.211 TRAIN episodes. No access to the privileged
L1.212-214 motions or sides. L1.214 qualifies this experiment, not
training. Replay each market's first 16 episodes exactly. Keep every
question including no-ops. This is query-specific supervision, not
an independently encoding student.

On the 64 active atoms, transform each private first-minus-second
response to doubled midrank. For a given sign pair, allow an edge
only if one signed difference strictly improves and neither falls.
Sort edges by descending minimum rank improvement, then maximum,
then ascending unordered atom IDs. Move as much as possible down
the list within L1.211 per-slot room. A donor cannot later receive,
or vice versa. This is greedy and makes no claim of global optimality.
Build paths for (+,+), (+,-); the other two paths are exact sign
reflections. The cap is the minimum amount reached by both paths
and the L1.211 common budget. Truncate both to that same amount.
Record the fraction of absolute movement retained and verify exact
storage, original support, and no source veto for the signed choices.

Use human ratings, both opposite, original private score signs, or
the exact expectation over four independent assignments per question.
Recompute the human global L1.211 action cut to the same budget,
trimming by its original normalized priority. Report stationary
performance, actual source and target accuracy, strict joint repairs,
losses, W and P. Require the human local selector to improve both W
and P over all five controls separately in both markets. If it fails,
do not sweep local priorities or infer any gain from source accuracy.
Use no new labels, no second-stage ranker and no held panels.
