# L2.64b: one frozen text pass on a new research source

[Input contract](l2-64a-judgments.md) · [Series](l2-series.md)

j6401 has only within-thread comparisons. Test whether shared judgment
of answer quality can change document posting impacts at indexing time.
This differs from reweighting the query on each competition in L2.62.
The readout stays closed until all training, controls and gates are locked.

Use the pinned L1 SlideOn model through the verified historical loader.
Encode all 403,666 answers in corpus order, including unjudged answers.
Encode fit then readout queries, not the unused partition. No qrels, IDs
or thread numbers enter the tokenizer. Pass raw stripped text with the
native task prefix. Limit each to 512 tokens including special tokens
using tokenizer truncation; log overflow counts. Cache Q64 and D192,
using descending native FP16-rounded impact, lower key on ties.
Keep a unit-normalized mean of the same normalized valid token states
input to the head, in FP16, strictly for offline learning or document
preparation. Never retrieve with or store these dense states in a
serving index. Record token counts before truncation. No new model.

First 32 and 256 per role before full flow. Replay two short rows singly
through the historical capture path, require cosine >= .98 on the sparse
representation and on the mean state. Require nonempty finite sparse
rows and unit pooled states. Recheck shard identity and exact cover.
The question and answer checks do not measure retrieval. Keep all
artifacts private to Rio with job lock, hashes, timing and failed
attempts. No official evaluation files.
