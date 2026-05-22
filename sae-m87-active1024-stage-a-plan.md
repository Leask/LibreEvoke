# SAE M87 Active-1024 Stage-A Probe

Status: active. M85 showed that k512 improves NDCG and Recall but still leaves
MRR/top-positive ordering outside the Stage-A gate. M86 low-dose and normal
positive-margin losses degraded MRR, so qrel-margin scalar supervision is not
the next promising path.

M87 tests one clean question:

```text
Can the current representation close Stage A if active support is no longer the
main bottleneck?
```

The first run uses `latent_dims=8192`, `active_dims=1024`, KL `4.0`, pairwise
`0.5`, reconstruction `0.25`, and no qrel-positive correction. If it passes,
Stage A is representation-feasible and the next work is support compression. If
it fails, the model needs a different representation or atom allocation method,
not more scalar loss tuning.
