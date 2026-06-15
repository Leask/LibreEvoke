# M1000 SAE-BM25 Atom Retrieval Plan

## Goal

Explore whether the BM25-V idea from `2603.05781v1` transfers to text-side
SAE atoms:

- Treat SAE latent atoms as posting terms.
- Treat document SAE activation magnitude as term frequency.
- Compute corpus `df/idf` over SAE atoms.
- Retrieve with BM25 over atom postings before any learned scorer.

This is intentionally separated from the main M307/M3xx learned-fusion line.
The first goal is not to train a new model, but to test whether the current SAE
atom vocabulary already has a healthy BM25-compatible posting structure.

## Paper Mapping

The paper uses ViT patch SAE activations as visual words:

1. Patch features -> SAE top-k atoms.
2. Sum-pool patch activations into image-level term frequencies.
3. Apply post-pool top-k clipping.
4. Compute `df/idf` over visual words.
5. Use BM25 as sparse first-stage retrieval.
6. Optionally rerank the sparse candidate set with dense vectors.

For text we do not yet have patch-token SAE activations. The M1000 smoke uses
global PPLX/Snowflake-style embeddings as the source representation:

1. Query/document embedding -> existing text SAE atoms.
2. Clip document atoms to `doc_active_k`.
3. Clip query atoms to `query_active_k`.
4. Use document atom activation as BM25 term frequency.
5. Use query atoms either as binary terms or query-weighted terms.

The key diagnostic is whether atom `df` is heavy-tailed enough for IDF to help.
If high-DF atoms dominate, learned fusion is probably trying to repair a bad
posting vocabulary.

## M1000.0 Smoke

Dataset:

- `nfcorpus_dev_120`, using existing M190/PPLX 1024 materialized corpus.

Checkpoint:

- `/home/huoju/leask/runs/ii42-m190-m150-fusionnorm-strictscale-v1/bm25sae_stageb_best.pt`

Variants:

- `dot`: existing SAE dot-product posting score.
- `bm25_binary_query`: BM25 over SAE atoms; query atom presence only.
- `bm25_query_weighted`: BM25 over SAE atoms, multiplied by normalized query
  atom activation.

Sweeps:

- `doc_active_k`: `16, 32, 64`
- `query_active_k`: `16, 32, 80`

Metrics:

- Recall@100, MRR@20, NDCG@10, MAP@100.
- Atom `df` diagnostics: active atoms, head ratio, Zipf slope proxy, average
  postings touched per query.

Pass Signal:

- BM25 atom retrieval improves over or approaches dot SAE on Recall@100 while
  reducing fanout.
- Stronger signal: BM25 atom retrieval improves NDCG/MAP without learned
  scorer.

Fail Signal:

- BM25 atom retrieval loses large recall vs dot SAE and atom `df` is flat or
  high-DF dominated.
- This would imply global embedding SAE atoms do not behave like BM25-V visual
  words; we would need sentence/chunk/token-level atom pooling before this
  route is fair.

## Non-Goals

- No learned fusion in M1000.0.
- No modification of M307 training outputs.
- No use of spark-1 while the main session is using it.
- No claim about full BEIR15 until at least two small and one medium dataset
  pass this smoke.

## M1000.1 Follow-Up

Status: completed.

Changes:

- Added `doc_active_k=8` to test a more aggressive clipping regime.
- Added `df_max_ratio` sweep to diagnose high-DF atom noise.
- Added richer `df/idf/fanout` diagnostics.
- Added medium dataset smoke on `fiqa_dev_120`.

Decision:

- Continue M1000.
- Treat SAE-BM25 as first-stage admission/recall, not final top-rank scoring.
- Low-active clipping is the strongest control found so far.
- High-DF filtering is diagnostic and possibly adaptive; it is not a universal
  fixed threshold.

## M1000.2 Next Step

The next test must address the biggest gap between the image paper and our text
setup: representation granularity.

BM25-V pools patch-level SAE activations. Our M1000.0/M1000.1 smoke used one
global embedding per document/query. The next experiment should simulate
text-side patching:

1. Split documents into short text segments or reuse existing chunks when
   available.
2. Encode each segment into SAE atoms.
3. Sum-pool segment atoms to document-level term frequencies.
4. Apply post-pool top-k clipping.
5. Score with SAE-BM25 and compare against global-vector M1000.1.

Pass signal:

- Better Recall@100 than global-vector SAE-BM25 at similar or lower touched
  docs.
- No severe NDCG/MAP collapse.
- Healthier df distribution: lower max/head df ratio without losing rare
  positive evidence.

Fail signal:

- Segment pooling explodes touched docs/postings without recall gain.
- Top-rank metrics collapse versus global-vector dot and BM25 weighted.

Only after M1000.2 passes should we integrate this with M307-style learned
posting scoring.

## M1000.2 Result

Status: completed for `nfcorpus_dev_120`.

Result:

- Document segment pooling was implemented with PPLX segment embeddings.
- The pooled segment surface did not beat the global-vector M1000.1 baseline.
- Inside the pooled segment surface, BM25/IDF clearly beat raw dot scoring.

Decision:

- Do not promote document-only segment pooling as-is.
- Keep BM25-over-atoms as a valid primitive.
- The next blocker is query/document granularity mismatch.

M1000.3 should test one of these:

1. Query-side phrase/subquery atom pooling.
2. Segment-pooled document admission followed by global dot or M307 scorer.
3. Unified lexical+SAE posting surface where lexical BM25 anchors query terms
   and SAE segment atoms provide semantic expansion.

The route remains worth exploring, but the breakthrough is not "split documents
and pool atoms" alone.

## M1000.3 Query-Side Pooling Result

Status: completed for `nfcorpus_dev_120`.

Result:

- Query phrase/subquery atom pooling was added.
- Replacing global query atoms with phrase-pooled query atoms was clearly worse.
- Mixing phrase atoms into global query atoms gave only a tiny top-rank gain.
- Binary query BM25 was more robust than query-weighted BM25 when phrase atoms
  were mixed into the query surface.

Decision:

- Do not promote query phrase pooling as a mainline path.
- Keep phrase atoms only as a possible small expansion signal.
- Move the next M1000 step to a true unified posting surface.

## M1000.4 Unified Lexical+SAE Posting Surface

Status: active smoke.

Rationale:

The paper-inspired direction is not "SAE atoms only". The more product-relevant
shape is:

1. Lexical BM25 terms anchor exact query intent.
2. SAE atom terms add semantic expansion.
3. Both surfaces are represented as sparse posting terms with `tf`, `df`, IDF,
   and fanout/cost diagnostics.

This test deliberately stays below learned scoring. The goal is to determine
whether unified postings are already a better first-stage retrieval primitive
than either lexical BM25 or SAE-BM25 alone.

Implementation:

- Script: `scripts/research_sae_m1000_unified_posting_surface.py`
- Lexical namespace: simple lowercased token BM25 from `documents.jsonl` and
  `queries.jsonl`.
- SAE namespace: current M1000 SAE atom BM25.
- Unified score surfaces:
  - raw score sum: lexical BM25 + `scale * SAE_BM25`;
  - per-query normalized score sum: normalized lexical + `scale * normalized
    SAE_BM25`.

Current smoke limitation:

- The first M1000.4 runs use M190 row-build validation surfaces, not official
  full corpus. They are valid for comparing scoring variants on the same
  candidate/evaluation surface, but they must not be mixed with official
  full-corpus BEIR results.

Pass signal:

- Unified lexical+SAE improves top-rank quality over SAE-only without severe
  Recall@100 loss.
- Stronger signal: unified surface improves Recall@100 and top-rank metrics
  together.

Fail signal:

- Unified surface only adds lexical noise or only works on one narrow dataset.
- SAE-only remains strictly better across Recall/MRR/NDCG/MAP.

Decision rule:

- If `nfcorpus` and at least one medium surface both show top-rank gains, M1000
  should proceed to an official full-corpus canary and then a real posting-level
  unified index design.
- If the gains vanish on full corpus, keep M1000 as a diagnostic/indexing idea
  rather than a product route.
