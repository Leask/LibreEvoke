# BM25v Embedding Model Comparison

## Goal

Use the same embedding shape as `commons-dev` before judging BM25v quality.
Commons currently uses:

- model: `Snowflake/snowflake-arctic-embed-m-v2.0`;
- asymmetric encoding: documents are embedded without a prefix; queries use the
  Snowflake retrieval prompt, represented in our TEI-compatible fixture path as
  the `query: ` prefix;
- output vector: first `256` dimensions, L2-renormalized;
- database storage/query shape: `rabitq8(256)` through VectorChord.

BM25v should therefore treat `snowflake-256` as the primary development
baseline. `bge-m3-256` remains useful only as an embedding-model sensitivity
control with the same 256-dimensional vector shape.

This report uses two vector oracles:

- normalized float exact oracle: isolates embedding-model quality before
  quantization or ANN recall;
- `rabitq8(256)` full-scan oracle: stores vectors through VectorChord
  `rabitq8(256)` and scores every row against a quantized query vector. This
  isolates quantization quality before vchordrq ANN candidate-window recall.

## Fixture

Balanced fixture root:

`/Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k`

Generation policy:

- datasets: `scifact`, `fiqa`, `scidocs`, `quora`;
- 2,000 documents per dataset/model;
- 50 qrels-backed queries per dataset/model;
- qrels-aware sampling: pick queries first, force every positive qrels document
  for those selected queries into the fixture, then add deterministic
  distractors;
- max embedded text length: `1536` characters;
- device: Apple MPS;
- model pair:
  - `snowflake-256`: Snowflake Arctic Embed v2.0, `query: ` prefix, truncate to
    256 dimensions, renormalize;
  - `bge-m3-256`: BGE-M3, truncate to 256 dimensions, renormalize.

Raw result:

`docs/performance/data/diagnostics/bm25v-embedding-sensitivity-balanced2k-current.json`

## Quality Matrix

| Dataset | Lexical recall@100 | Snowflake hybrid recall@100 | BGE hybrid recall@100 | Snowflake ndcg@10 | BGE ndcg@10 | Snowflake MAP@100 | BGE MAP@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| scifact | 0.960000 | 0.980000 | 0.960000 | 0.821107 | 0.844136 | 0.782093 | 0.805653 |
| fiqa | 0.798825 | 0.950254 | 0.911397 | 0.659266 | 0.631814 | 0.596862 | 0.575519 |
| scidocs | 0.521000 | 0.658000 | 0.626000 | 0.353461 | 0.339176 | 0.263947 | 0.255466 |
| quora | 0.985238 | 1.000000 | 1.000000 | 0.948307 | 0.947578 | 0.929835 | 0.929062 |

Mean hybrid metrics over the four balanced 2k fixtures:

| Model | recall@100 | ndcg@10 | MAP@100 | precision@10 |
| --- | ---: | ---: | ---: | ---: |
| snowflake-256 | 0.897063 | 0.695535 | 0.643185 | 0.173000 |
| bge-m3-256 | 0.874349 | 0.690676 | 0.641425 | 0.167000 |

## Quantization Guard

`rabitq8(256)` full-scan quality is effectively neutral on this balanced 2k
matrix. The comparison below is `rabitq8(256)` hybrid full-scan minus normalized
float hybrid exact. Small positive values here should not be over-interpreted;
they mostly mean quantization changed tie/order boundaries without hurting
qrels quality at this fixture size.

| Model | recall@100 delta | ndcg@10 delta | MAP@100 delta | precision@10 delta |
| --- | ---: | ---: | ---: | ---: |
| snowflake-256 | +0.000000 | +0.004443 | +0.002946 | +0.002500 |
| bge-m3-256 | +0.001000 | +0.004023 | +0.005120 | +0.001000 |

Per-dataset Snowflake recall stayed unchanged after `rabitq8(256)` quantization:

| Dataset | Float recall@100 | `rabitq8(256)` recall@100 | Delta |
| --- | ---: | ---: | ---: |
| scifact | 0.980000 | 0.980000 | +0.000000 |
| fiqa | 0.950254 | 0.950254 | +0.000000 |
| scidocs | 0.658000 | 0.658000 | +0.000000 |
| quora | 1.000000 | 1.000000 | +0.000000 |

## ANN Candidate Guard

The next guard measures the actual VectorChord `vchordrq` path over
`rabitq8(256)`. This is not the same as the quantization guard above:

- exact reference: full-scan `rabitq8(256)` distances, then exact hybrid
  rerank;
- ANN source: `vchordrq` over `rabitq8_l2_ops`;
- index shape for this local fixture: `lists = 256`;
- evaluated probes: `16`, `32`, `64`, `128`;
- evaluated candidate windows: `50`, `100`, `300`;
- final hybrid depth: `top_k = 100`.

Raw result:

`docs/performance/data/diagnostics/bm25v-rabitq8-ann-balanced2k-current.json`

Mean results over SciFact, FiQA, SciDocs, and Quora:

| Model | Probes | Candidate K | Vector candidate recall | Hybrid top-100 overlap vs quantized exact | Hybrid NDCG vs quantized exact | qrels recall@100 | ANN mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| snowflake-256 | 16 | 100 | 0.5455 | 0.8296 | 0.9902 | 0.8857 | 1.017 |
| snowflake-256 | 64 | 100 | 0.8721 | 0.9067 | 0.9967 | 0.8916 | 1.588 |
| snowflake-256 | 128 | 100 | 0.9666 | 0.9207 | 0.9977 | 0.8926 | 1.788 |
| snowflake-256 | 128 | 300 | 0.9291 | 0.9975 | 0.9999 | 0.8946 | 1.788 |
| bge-m3-256 | 16 | 100 | 0.5317 | 0.8122 | 0.9894 | 0.8648 | 1.128 |
| bge-m3-256 | 64 | 100 | 0.8725 | 0.8933 | 0.9962 | 0.8779 | 1.582 |
| bge-m3-256 | 128 | 100 | 0.9708 | 0.9075 | 0.9974 | 0.8737 | 1.853 |
| bge-m3-256 | 128 | 300 | 0.9381 | 0.9970 | 0.9999 | 0.8753 | 1.853 |

At this 2k-fixture scale, `probes=128` and `candidate_k=300` is the first
configuration that makes the hybrid candidate union nearly indistinguishable
from quantized exact rerank. Snowflake loses about `0.0025` mean qrels
recall@100 versus quantized full-scan exact, while BGE-M3 is unchanged on mean
qrels recall@100. Smaller candidate windows are too aggressive for top-100
hybrid parity even when vector-only candidate recall looks high.

## Interpretation

The embedding model matters, but the direction is not uniform across datasets.

Snowflake 256 is better on FiQA and SciDocs under this Commons-aligned shape.
BGE-M3 256 is better on SciFact for NDCG/MAP, while Quora is effectively tied.
The mean difference is small but favors Snowflake 256:

- recall@100: `+0.022714`;
- ndcg@10: `+0.004859`;
- MAP@100: `+0.001760`;
- precision@10: `+0.006000`.

This is enough to justify making Snowflake 256 the primary BM25v baseline,
because it matches production storage and does not lose quality in aggregate.
BGE-M3 should stay in the matrix as a sensitivity guard, not as the default
development target.

Snowflake's asymmetric embedding contract is part of the baseline, not an
optional tuning detail. The fixture generator now carries separate document and
query prefixes; the Snowflake profile keeps document prefix empty and query
prefix set to `query: `. If using SentenceTransformers directly, the equivalent
query-side form is `prompt_name="query"`; if using raw Transformers or TEI, use
the explicit `query: ` prefix on queries only.

## Commands

Fixture generation shape:

```bash
python3 scripts/prepare_bm25v_standard_datasets.py \
  --profile beir-scifact-snowflake-256 \
  --output-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k \
  --docs-limit 2000 \
  --query-limit 50 \
  --qrels-aware \
  --embedding-device mps \
  --batch-size 4 \
  --batch-sleep-seconds 0.05 \
  --max-text-chars 1536 \
  --overwrite
```

Embedding sensitivity comparison:

```bash
python3 scripts/benchmark_bm25v_embedding_sensitivity.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k \
  --datasets scifact,fiqa,scidocs,quora \
  --models snowflake-256,bge-m3-256 \
  --docs-limit 2000 \
  --query-limit 50 \
  --include-rabitq8 \
  --rabitq8-dsn dbname=postgres \
  --output docs/performance/data/diagnostics/bm25v-embedding-sensitivity-balanced2k-current.json
```

ANN candidate guard:

```bash
python3 scripts/benchmark_bm25v_rabitq8_ann.py \
  --fixture-root /Volumes/Betty/Tmp/psql_bm25s_dataset_cache/bm25v_balanced_2k \
  --datasets scifact,fiqa,scidocs,quora \
  --models snowflake-256,bge-m3-256 \
  --docs-limit 2000 \
  --query-limit 50 \
  --top-k 100 \
  --candidate-ks 50,100,300 \
  --probes 16,32,64,128 \
  --lists 256 \
  --output docs/performance/data/diagnostics/bm25v-rabitq8-ann-balanced2k-current.json
```
