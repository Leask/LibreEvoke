# L3.0 TF: lossless lexical input cache, not retrieval

[Work census](../l3-0-work.zh.md) and [witness](../l3-0-witness.zh.md)
each needed a fresh full pass. Can the next full-corpus TRAIN experiments
reuse a single unordered bag of raw counts per passage without changing
the evidence? This artifact is not a BM25 score, production index, claim of
savings, or permission to start training.

- Only the SHA-pinned T2Ranking shared collection and queries.train.tsv.
  No qrels, held questions, labels, mining, ranking, models, pruning, SQL,
  or changes to d8803/d8804, g3001, j3002 or their acceptance rules.
- Reuse the exact v3001 compiled probe and ICU files. Parse each full
  document with mode 0. Strip only record terminators. Keep aliases, empty
  bags and repetitions; use first-occurrence vocabulary order. Verify
  2,303,643 unique PID strings, NUL-delimited f3001 PID order hash, source
  length/hash and 362,467,702 distinct document/term incidences. Never
  infer that a PID is its row number.
- Private CSC int32 (row ordinal, raw TF), int32 lengths, fixed 32-byte
  SHA-256 keys over UTF-8; no raw text or vocabulary written. Check key
  uniqueness. Keys are linkable, not anonymous: keep all arrays on Rio.
  Hash each file, reopen read-only, require strictly increasing row IDs
  per column and positive counts. Compare the entire reconstructed CSR
  hash and every length with the original. Compare independent y3001
  frequency extraction on the first 32 documents, rows 256, 32768, every
  100,000 and the final row (one-based). No sample re-tokenization outside
  this panel except a synthetic repetition control.
- Replay v3001's ordered 2,048 TRAIN questions and cyclic parser mask
  (2,042 eligible). Require exact equality of all w3001 I/I and P/I DF
  work summaries from persisted column pointers, including absent terms,
  tail and heavy-key buckets, and y3001 I/I parity. No winner selection.
  A pass only certifies raw input reuse. Later ranking still requires a
  separately locked score, zero exclusion, boundary ties and all rivals.
- One noncompeting Rio CPU with nice >=15, no GPU, exclusive supply lock,
  >=16 GiB available memory and disk, <=12 GiB address space, 2,500 CPU
  and 3,600 wall seconds. Check 32, 256, 32,768 and every 100k rows.
  Abort if 32,768-row scan CPU projects above 2,050 seconds. No overwrite
  or replacement after failure. Only consume a clean, hash-verified
  terminal receipt and matching private files. Keep offline provenance.
