# L2.43b: matched pre-encoded CPU retrieval cost

[Historical control](l2-43a-dense.md) · [Frozen sparse baselines](../l2-41a-route.zh.md)

Engineering diagnostic, not a product benchmark or a promotion criterion.
Use all 3,096 FIT rows and all 57,600 documents. No SQL, ANN, filters,
encoder, query-key selection or network. The dense path is **exhaustive**,
not a claim against tuned ANN or batched/GPU serving.

- Compare FP16 PPLX documents and FP32 queries (Rounded from L2.43a)
  with the frozen FP16 semantic D192 Anchor, Q64 and Anchor + all lexical
  terms (All); FP32 queries and accumulation. Sparse keys are preweighted.
  Measure realized contiguous array bytes, including CSC pointers, excluding
  dictionary, encoder weights, transient scores and shared row IDs. Count
  actual DF lookups. Reuse a single in-memory sparse matrix across arms but
  count just the necessary columns per index.
- One pinned Rio CPU, warm resident arrays, 16 warmups per arm. For every
  query run all four arms in a balanced cyclic order, rotating the start
  every question. No time trimming. Quantify mean, median and p95 per arm,
  and paired fraction faster than exhaustive scan. Save raw timings.
  Single-thread x86 AVX2/F16C dense dot, scalar inverted accumulation;
  identical selection (top 100 including zero slots, row ID as tie break).
  Include accumulator setup, traversal, ID setup, selection and sorting.
  Exclude calls across the FFI, array validation and result checking.
- Validate every top-100 against independent FP64 scoring via the returned
  scores: IDs must be unique and sorted and no omitted row strictly better;
  no rank beyond 1e-5 absolute plus 2e-5 relative numeric envelope.
  Recompute tie-aware quality for every query, check against frozen metrics,
  report any tie or precision effects. Abort on numerical drift outside the
  envelope or nDCG or R@100 absolute mean difference above .001.
  Do not claim speedup at matched recall if performance differs.
