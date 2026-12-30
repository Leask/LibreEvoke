# L2.66b: Bengali encoding only

[Eligibility](l2-66a-bn.md) · [Protocol](l2-65b-pass.md) · [Series](l2-series.md)

j6611 passed the original data gate, including its distinct-question
extension. Require that exact receipt, code identities, reconstructed
roles and counts. Reuse the L2.65b protocol on Bengali instead of
Swahili. The model file has float32 tensors. Select the native top
64/192 first, then round impacts to FP16 explicitly; preserve support
or stop. No alternate precision on overflow. Record the actual tensor
precision of the run separately from index precision. Compare with
independent single-row reference inference under the same cut and
rounding. Score no queries here. Never encode the 327 unused questions.
Record marker IDs, padded budget, truncation, timing, support and peak
device allocation. No alternate model, retries with different parameters,
test, dev, label selection or online reranking.
