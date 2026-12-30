# L1.261: query-only counterfactual measurement

L1.260 rejects sign-only correction. Before using more labels,
check whether deleting one content token exposes query-specific
structure on the SAME original Q64. This is an offline measurement,
not permission for additional inference calls on the product path.

Use L1.245 TRAIN lists and L1.211 TRAIN probe query IDs, in their
original order. Read only TRAIN query text from examples. Read roster IDs only; do not
use grades, titles, product vectors, target directions, US FIT,
confirmation or replication labels. Pin the original rosters, codes
and SlideOn model. Keep the original length-stable groups of 32
queries, subbatches of 16 and tokenizer. Require exact Q64 ID and
FP16 value replay on every unmodified query. First 32 queries in
each market/task, then replay with a 256 checkpoint and full sets.

Obtain real offsets and special-token masks. Do not drop the prompt,
tokens crossing the prompt boundary, padding or special tokens.
If fewer than two eligible content tokens remain, skip intervention
but retain the row. Otherwise delete each eligible token ID in turn,
compact sequence positions, preserve padding side and original
batch width and do not retokenize. An absent intervention is a
no-op in its batch. Check that such controls reproduce original slots.
A subword or UTF-8 fragment need not be a complete word. We measure
sensitivity to token deletion and resulting position changes, not
causal attribution to a natural-language word.

Save the original 64 slots' activations before Q64 truncation after
each intervention, as well as membership in the new Q64. Distinguish
lost activations from surviving responses below the cutoff. Do not
store texts or train. Require exact prefix replay, no changes to
untouched rows and at least half of the queries in every cell with
two eligible tokens and nonconstant response across deletions.
If successful, test the information in the counterfactual differences
against raw strength, truncation and scrambled controls. Do not equate
sensitivity with relevance or online efficiency.
