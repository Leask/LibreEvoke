# L3.6: joint document acceptance and frequency versus variation

2026-12-29 UTC. Locked after the [L3.3 pilot](../l3-3-corpus.zh.md)
and before the extension terminal or any full-corpus statistics. Follow
the [document contract](l3-3-corpus.md), [TF](l3-0-lex-cache.md),
[identity census](l3-0-census.md) and [readout](l3-4-paired.md).

## What could go wrong?

Equal lengths do not prove equal joins. Accept only the shared original
position order, including 31 empty lexical bags. Never map a corpus
position by query, token equality, role or deduplicated vector number.

1. Require external pins for the completed pilot and TF and the already
   observed extension lock and code. Only after the producer is gone,
   acquire both locks and confirm clean exit, exact receipt hash and done,
   locked budgets, complete file sets, source packages, log and intended
   parent links. Obtain and pin the new receipt separately before reuse.
   A lock, a log tail or a collection of shards is not a terminal.
2. Re-read the document-only TSV through the established authenticated
   records iterator. Replay the frozen role-marked document byte sequence
   on CPU; no model forward pass. Check ordered length-framed hashes for
   every block. Match f3001's untruncated lengths, truncation counts and
   duplicate excess. Only consume the five previously exposed document
   inputs per TRAIN example from the first 256 and their dk/dw; no sign
   files, roles, hidden endpoint, query decode, qrels or query inference.
   The redacted input envelope is mixed: verify its full byte digest but
   parse only the pre-pinned prefix. Require 1,280 distinct cache keys.
3. Reconstruct each reused sparse row from the trusted FP32 matrix by
   dropping zeros, require exact FP16 representation, compare atom IDs
   and weight bits. Check all local aliases bitwise, recount hits (may
   exceed distinct inputs), fresh encodes and aliases independently. A
   cross-block match to an independently encoded input is not itself a
   cache hit. Report changed support vs changed amplitude against first
   occurrence separately. Do not coalesce rows; flag any drift for review
   before ranking. Hash identity is for diagnosis, not deduplication.
4. Verify every NPZ, sidecar, ordered manifest, stream digest and total
   against the terminal; td3301 owns only row zero's block, te3301 owns
   all subsequent blocks. Reuse the existing validated semantic loader
   and invert its tiles by independent coordinate sorting. Require
   identical ordered sizes, atom IDs, half bits, total postings and DF.
   Verify tf3001 receipt, source/order and all arrays, including lengths
   reconstructed from postings. No hidden labels or scored queries.
5. Test negative controls: stale lock/receipt, interrupted process,
   mismatched package/CPU, mutated log, partial or extra file, reordered
   sidecars, shifted inputs, changed prior support or weights, alias
   drift, missing cache hits, incomplete generator and short tail.
   Exercise the same terminal and materialization paths with synthetic
   data on Ann. A live audit needs a separate supervisor lock and budget.

## Document-only diagnostic, fixed before observation

High DF alone is not the same as uniform evidence. For each atom let
`p = DF/N`, and let `W` be its weight on a uniformly selected document
position, zero for missing. The population variance equals the sum of
`p(1-p) E[W | live]^2` and `p Var(W | live)`. Equivalently two independent
positions have expected squared difference twice this variance. Compute
the two terms with FP64 sums and include zero-valued positions. Test
the identity by exhaustive pairs, including fully present constants,
fully present varying weights, rare binary atoms and unused atoms.
Report atom counts, posting counts, squared mass, both variance terms
and total for disjoint DF bands: unused, (0,1%), [1%,10%), [10%,50%),
[50%,100%]. Report D192 saturation. Never infer posting utility, query
traffic or model quality from this alone: marginals omit query weights,
atom covariance and relevance. No selection or pruning at this stage.
