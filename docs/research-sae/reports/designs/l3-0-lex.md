# L3.0v: lexical key observability before any Chinese ranking runs

[Text census](l3-0-text.md) · [TRAIN protocol](l3-0-t2.md)

Hypothesis: directly applying the prior letter-run BM25 analysis or the
raw-query parser to mostly unsegmented input may suppress lexical
evidence. Compare keys, not scores. Do not select a lexical coefficient.
Only T²Ranking TRAIN and the frozen common corpus after u3001, plus the
same read-only C sources at 9c5c5c0c87a77026dbad20a291a0323d686fefe9.
No production change or server. No use of the result as independent data.

- First 2,048 unique TRAIN questions ordered by SHA256 of
  "L3.0v/" + normalized text. Keep every judgment for each. Do not backfill
  unsupported syntax or absent grades. Save ordered ID digest, no text.
  Measure all topics, separately report parser exceptions and whether
  any known positive exists. A control assigns the next query in cyclic
  order to the same documents. This is a placebo, not negative labeling.
- R/R: prior L2.66 NFKC casefold + Unicode letter/number run pattern on
  both sides. P/I: actual classic simple positive terms from
  evoke_parse_query_string then evoke_normalize_query, documents from
  evoke_tokenize_text. Separate nonclassical, non-simple, empty or invalid
  parsed topics, never treat those as negative decisions. I/I: tokenize
  both sides with the document tokenizer. Use the default text options,
  pinned ICU, no index, no PostgreSQL. Compare all arms on common simple
  topics for which both the original and control are valid. This does
  not test every SQL overload, a deployment, or the SAE pathway.
- Per question: distinct keys; whether token sets differ; fraction of
  documents with any shared key by explicit grade, averaging per question
  with that grade. Also whether ANY grade 2/3 document shares a key on
  positive-bearing questions. Report paired gains and losses. Compare
  against the placebo on the same denominator. Key presence is neither
  retrieval nor specificity. A rise across all grades could add work.
- Threshold for pursuing symmetric tokenization as a required diagnostic
  control, not a winner: >=90% usable pair coverage, >=512 questions with
  positive judgments, and I/I net >=10 percentage points above both P/I
  and R/R on any positive hit, and >=10 points above its own placebo.
  Otherwise do not presume the effect. No weighting tweaks. A pass must
  be followed by actual DF-work and discrimination checks before scoring.
- One idle-priority CPU core on Rio, shared supply writer lock, no GPU,
  <=3 GiB address space, 300 CPU seconds and 600 wall seconds. Reuse the
  private corpus; no SQL, user-facing output or raw examples. System ICU
  76.1 runtime with matching Debian 76.1-4 headers only, isolated under
  the L3 workspace; no system installation.
