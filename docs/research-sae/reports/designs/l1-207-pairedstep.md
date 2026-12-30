# L1.207: same-intent transfer across two product witnesses

Take the full primary TRAIN rosters from L1.206. Frozen original
SlideOn, original prompts, title prefix 500 characters, Q64 and D384
or shorter, FP16, semantic only. Pilot first 16 episodes per market,
then require exact prefix replay. Use all remaining rows, no tuning.

For each source product pair A,B and query separately, let h be the
difference of A and B document weights at that query's slots. Use a
single binary quantum per query, equal to the largest FP16 spacing at
its current weights. Bound each slot change by 25% and distance to the
upper binade boundary, rounded down to whole quanta. Start at zero
change and greedily move quanta from the smallest available h to the
largest, stopping at equal values. Resolve ties by atom ID independent
of grades. Require both signs representable in FP16, with exactly the
same mass, movement and unchanged support. The second query uses the
negative canonical direction. No target product affects the change.

Compare the human assignment, its reflection, the native orientation
(sign of the frozen source difference-in-differences; choose positive
at zero), and no intervention. Human and reflected averaging is the
expected random sign result, not a new model. Measure actual source
and opposite-pair strict wins, both wrong, and net. Count action and
orientation disagreement. Check the two source directions separately
then average within the episode. Never claim two independent samples.
Require a strict human advantage on transferred W and P versus every
control in each market, and no source-side losses vs no movement.
Report the small intersection-free subset descriptively. No student
training, no new ranking exposure at runtime, no use of sealed panels.
