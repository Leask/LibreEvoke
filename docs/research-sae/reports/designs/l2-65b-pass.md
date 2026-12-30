# L2.65b: multilingual encoding before a single cross-article readout

[Eligibility](l2-65a-article.md) · [Series](l2-series.md)

A conditional encoding job only. Require passed j6501 eligibility and
reconstructed role identities **before** loading the model. No sorting
results, fitting, or readout judgments here. Use all fit plus readout
questions in locked order, no unused questions. All passages in input
order, title then newline then body. Never feed article IDs into the model.

Use local mSlideOn ef8016025bfd0ea10e44ee27c4038a5852b1018a and
the previously pinned L2.0/1 implementation. Each role marker goes after
the first token; no textual prefix. Use the native token mask, with at most
511 tokens including ordinary special tokens before inserting the marker.
Keep unmodified FP16-rounded scores, at most Q64 / D192 post-pooling,
ties lower ID. No dense document representations. Limit batches to 8,192
padded tokens, 128 passages. Require exact pre-head token ID agreement
with the prior reference on the first two non-truncated examples of each
role and >=.98 cosine against single-row reference encodings. Check
32, 256, then all, saving immutable hashed shards, rows and token
overflow counts. No new model/provenance requests beyond L2.65a.
