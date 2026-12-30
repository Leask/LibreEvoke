# L1.151: verify the query interface before changing the support

L1.150 rejects the learned mixed direction, not an encoder that can
change its own winners. First collect all effective query tokens just
before the SAE head on historical FIT, not only the winning tokens.
Do not train, open another split, restore a database or edit the model.

Run a length-ordered 16-query batch, replay that identical batch and
continue on all 2,164 queries with the frozen prompt and model. Capture
the actual tensors passed to the head. Check exact FP16 storage. Replay
each head chunk under original autocast and token top-k, pool at the
query level using maximum and nonnegative gate, apply the configured
cap before FP16, then the established Q64 cut after rounding. Require
exact equality to live output before and after cut. Require identical
zero-residual replay and check a finite gradient through the local
head path on the pilot, without any parameter update.

Separately compare to the historical query matrix including support,
changed weights, traffic (sum of FIT document frequencies of the
selected atoms), and actual semantic scores over existing keys.
Require exact support, weights and traffic against history to reuse
the historical zero point. If live replay succeeds but history differs,
report both, keep the original measurements, and make a prospective
matched-zero protocol before training, not an unreported correction.
Store no text. No new human evaluation, training or online change.
