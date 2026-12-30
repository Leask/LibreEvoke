# L2.46: pre-update numeric correction

[Unchanged protocol](l2-46-refresh.md). Run t4601 failed before the first
parameter update, producing only lock.json and failure.json (SHA-256
e1fa5079be5d2084c5bf6578d2b0e5dc042462f02f830a3605a077b4dd5101ca
and 2d326a9a569c0e86067b1757d3ac3ea8bb278f930e3e1f06f91a8ee34bbbab2d).
The original code remains on Rio; l2_refresh.py had digest
7e0b9420c48464aaafadc854928f6c60fbb955015294013bbbee3804fc578556.

Two initial CUDA score tensors failed bitwise equality (max absolute
difference 8.94e-8). Not a completed experiment, not proof of changed
competitors. In the new run, both competitors are selected with the same
single-thread CPU FP64 sum, splitting cutoff ties by mass. Cache the initial
choice, recompute the dynamic one, require exact equality of the underlying
initial weights **and** selected masses before any update. The loss and
gradients still use GPU FP32; the statistical gates, k, rows, folds and seeds
are unchanged. No weights from the failed process are reused.
