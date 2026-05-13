#!/usr/bin/env python3
"""Generate the BM25v pre-productization report."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTICS = REPO_ROOT / 'docs' / 'performance' / 'data' / 'diagnostics'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Generate the BM25v pre-productization report.',
    )
    parser.add_argument(
        '--embedding',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-preproduct-embedding-balanced2k-20260513.json'
        ),
    )
    parser.add_argument(
        '--ann',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-preproduct-rabitq8-ann-balanced2k-20260513.json'
        ),
    )
    parser.add_argument(
        '--prefix1-correctness',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-preproduct-vu5-prefix1-5k-q0-4.json'
        ),
    )
    parser.add_argument(
        '--prefix1-perf',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-preproduct-vu5-prefix1-5k-q0-24-perf.json'
        ),
    )
    parser.add_argument(
        '--prefix8-perf',
        type=Path,
        default=(
            DIAGNOSTICS /
            'bm25v-phase9-vu5-prefix-overlay-5k-q0-24-perf.json'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=REPO_ROOT / 'BM25v_PreProductization_Report.md',
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return str(value)
    return f'{float(value):.{digits}f}'


def fmt_delta(value: Any, digits: int = 3) -> str:
    if value is None:
        return 'n/a'
    numeric = float(value)
    sign = '+' if numeric >= 0.0 else ''
    return f'{sign}{numeric:.{digits}f}'


def fmt_bytes(value: Any) -> str:
    if value is None:
        return 'n/a'
    numeric = float(value)
    if numeric < 2048.0:
        return f'{numeric:.0f} B'
    return f'{numeric / 1024.0:.1f} KB'


def mean(values: Iterable[float]) -> float:
    collected = list(values)
    if not collected:
        return 0.0
    return sum(collected) / len(collected)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return '\n'.join(lines)


def model_label(model: str) -> str:
    if model == 'snowflake-256':
        return 'Snowflake 256'
    if model == 'bge-m3-256':
        return 'BGE-M3 256'
    return model


def embedding_summary_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for model in data['models']:
        lexical_recalls: list[float] = []
        hybrid_recalls: list[float] = []
        ndcgs: list[float] = []
        maps: list[float] = []
        rabitq8_deltas: list[float] = []
        for by_model in data['results'].values():
            result = by_model[model]
            lexical = result['lexical']['metrics']['recall@100']
            hybrid = result['hybrid']['metrics']['recall@100']
            lexical_recalls.append(lexical)
            hybrid_recalls.append(hybrid)
            ndcgs.append(result['hybrid']['metrics']['ndcg@10'])
            maps.append(result['hybrid']['metrics']['map@100'])
            rabitq8_deltas.append(
                result['delta_rabitq8_vs_float']['recall@100'],
            )
        rows.append([
            model_label(model),
            fmt(mean(lexical_recalls)),
            fmt(mean(hybrid_recalls)),
            fmt_delta(mean(hybrid_recalls) - mean(lexical_recalls)),
            fmt(mean(ndcgs)),
            fmt(mean(maps)),
            fmt_delta(mean(rabitq8_deltas)),
        ])
    return markdown_table(
        [
            'Model',
            'Lexical recall@100',
            'Hybrid recall@100',
            'Hybrid delta',
            'Hybrid nDCG@10',
            'Hybrid MAP@100',
            'rabitq8 recall delta',
        ],
        rows,
    )


def embedding_dataset_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for dataset, by_model in sorted(data['results'].items()):
        snowflake = by_model['snowflake-256']
        bge = by_model['bge-m3-256']
        lexical = snowflake['lexical']['metrics']['recall@100']
        rows.append([
            dataset,
            fmt(lexical),
            fmt(snowflake['hybrid']['metrics']['recall@100']),
            fmt(bge['hybrid']['metrics']['recall@100']),
            fmt_delta(snowflake['delta_rabitq8_vs_float']['recall@100']),
            fmt_delta(bge['delta_rabitq8_vs_float']['recall@100']),
        ])
    return markdown_table(
        [
            'Dataset',
            'Lexical recall@100',
            'Snowflake hybrid',
            'BGE-M3 hybrid',
            'Snowflake rabitq8 delta',
            'BGE-M3 rabitq8 delta',
        ],
        rows,
    )


def ann_setting_summary(
    data: dict[str, Any],
    *,
    probe: int,
    candidate_k: int,
) -> str:
    rows: list[list[str]] = []
    for model in data['models']:
        topk_overlaps: list[float] = []
        ndcgs: list[float] = []
        recalls: list[float] = []
        vector_recalls: list[float] = []
        ann_ms: list[float] = []
        for by_model in data['results'].values():
            probe_row = by_model[model]['by_probe'][str(probe)]
            candidate = probe_row['candidate_windows'][str(candidate_k)]
            exact = candidate['hybrid_vs_quantized_exact']
            topk_overlaps.append(exact['topk_overlap'])
            ndcgs.append(exact['ndcg_at_k'])
            recalls.append(candidate['qrels']['metrics']['recall@100'])
            vector_recalls.append(candidate['vector_candidate_recall'])
            ann_ms.append(probe_row['ann_latency_ms']['mean_ms'])
        rows.append([
            model_label(model),
            str(probe),
            str(candidate_k),
            fmt(mean(topk_overlaps)),
            fmt(mean(ndcgs), 4),
            fmt(mean(vector_recalls)),
            fmt(mean(recalls)),
            fmt(mean(ann_ms)),
        ])
    return markdown_table(
        [
            'Model',
            'Probes',
            'Candidate K',
            'Top-100 overlap',
            'nDCG vs exact',
            'Vector candidate recall',
            'Qrels recall@100',
            'ANN ms',
        ],
        rows,
    )


def cases(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return data['summary']['cases']


def prefix_correctness_table(data: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    for case, result in sorted(cases(data).items()):
        rows.append([
            case,
            fmt(result.get('all_exact')),
            fmt(result.get('all_full_oracle_exact')),
            fmt(result.get('mean_ms')),
            fmt(result.get('mean_batch_sql_ms'), 1),
            fmt(result.get('mean_batch_metadata_ms'), 1),
            fmt_bytes(result.get('mean_split_overlay_payload_bytes')),
            fmt_bytes(
                result.get(
                    'mean_tail_vector_upper_compact_proof_metadata_bytes',
                ),
            ),
        ])
    return markdown_table(
        [
            'Case',
            'Exact',
            'Full-oracle exact',
            'Query ms',
            'SQL batch ms',
            'Metadata ms',
            'Overlay bytes',
            'VU5 bytes',
        ],
        rows,
    )


def prefix_perf_table(prefix1: dict[str, Any], prefix8: dict[str, Any]) -> str:
    rows: list[list[str]] = []
    prefix1_cases = cases(prefix1)
    prefix8_cases = cases(prefix8)
    for case in sorted(prefix1_cases):
        p1 = prefix1_cases[case]
        p8 = prefix8_cases[case]
        rows.append([
            case,
            fmt(p1.get('mean_ms')),
            fmt(p8.get('mean_ms')),
            fmt(p1.get('mean_batch_metadata_ms'), 1),
            fmt(p8.get('mean_batch_metadata_ms'), 1),
            fmt(p1.get('mean_batch_fused_payload_ms'), 4),
            fmt(p8.get('mean_batch_fused_payload_ms'), 4),
            fmt_bytes(p1.get('mean_split_overlay_payload_bytes')),
            fmt_bytes(p8.get('mean_split_overlay_payload_bytes')),
        ])
    return markdown_table(
        [
            'Case',
            'Prefix 1 query ms',
            'Prefix 8 query ms',
            'Prefix 1 metadata ms',
            'Prefix 8 metadata ms',
            'Prefix 1 fused payload ms',
            'Prefix 8 fused payload ms',
            'Prefix 1 overlay',
            'Prefix 8 overlay',
        ],
        rows,
    )


def render_report(
    embedding: dict[str, Any],
    ann: dict[str, Any],
    prefix1_correctness: dict[str, Any],
    prefix1_perf: dict[str, Any],
    prefix8_perf: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    return f"""# BM25v Pre-Productization Report

Generated at: `{now}`

## Executive Decision

BM25v is ready to move from broad engine exploration into a focused
PostgreSQL-facing engineering prototype. It is not ready to be marketed as a
stable user-facing index yet.

The core engine direction is now credible:

- hybrid retrieval quality improves over lexical-only retrieval on the
  balanced BEIR fixtures;
- Snowflake 256 is the stronger default embedding line for the current
  workload;
- rabitq8 full-scan quantization is recall-neutral in the primary Snowflake
  runs;
- VectorChord/rabitq8 ANN candidates can get very close to exact quantized
  hybrid top-k under the conservative probe/window setting;
- VU5 compact-proof overlays preserve exactness on the full-oracle guard while
  making the production-like per-query overlay small enough to productize.

The remaining risk is not a single missing scheduler trick. The remaining risk
is product engineering: SQL API shape, storage lifetime, crash/recovery
behavior, background maintenance, replication/base-backup semantics, and
larger-scale validation.

## A. Engine Quality And Recall

The current productization baseline uses the balanced 2k BEIR fixtures
(`fiqa`, `quora`, `scidocs`, `scifact`), 50 queries per dataset, normalized
float exact hybrid scoring, and 256-dimensional embeddings.

{embedding_summary_table(embedding)}

Dataset-level recall:

{embedding_dataset_table(embedding)}

Interpretation:

- Snowflake 256 should remain the default research baseline. Its mean
  recall@100 is `0.897`, versus `0.874` for BGE-M3 256 on the same fixture
  shape.
- BGE-M3 is still useful as a sensitivity guard, but it does not currently
  justify becoming the primary line.
- The Snowflake path correctly uses asymmetric embeddings: document embeddings
  and query embeddings come from their model-specific document/query encoding
  path in the prepared fixtures.
- rabitq8 full-scan does not reduce Snowflake recall@100 in this matrix.

## B. ANN Candidate Boundary

The ANN guard measures VectorChord/rabitq8 candidate quality against exact
quantized hybrid ranking. It is not the final BM25v executor; it is the
candidate-quality boundary we need before committing to an ANN-backed
product path.

Balanced setting:

{ann_setting_summary(ann, probe=64, candidate_k=100)}

Conservative setting:

{ann_setting_summary(ann, probe=128, candidate_k=300)}

Interpretation:

- The conservative setting is close enough to exact quantized hybrid ranking
  to be a viable SQL-prototype default: mean top-100 overlap is about `0.998`.
- The balanced setting is faster but loses enough candidate overlap that it
  should stay a tuning candidate, not a product default.
- The next prototype should preserve the ability to rerank exact fused scores
  after ANN candidate generation.

## C. VU5 Engine Readiness

Prefix-1 compact proof, q0-q4, full-oracle correctness guard:

{prefix_correctness_table(prefix1_correctness)}

Prefix-1 versus current prefix-8 production-like path, q0-q24, full oracle
disabled:

{prefix_perf_table(prefix1_perf, prefix8_perf)}

Interpretation:

- Prefix-1 is exact on the q0-q4 full-oracle guard for all four 5k fixtures.
- Prefix-1 reduces overlay payload from `1452 B` to `332 B` and VU5 metadata
  from `1372 B` to `252 B` in the q0-q24 production-like runs.
- Prefix-8 remains the safer default until prefix-1 receives broader
  q0-q24 full-oracle or equivalent miss-diagnostic validation.
- The remaining production-like latency is no longer dominated by overlay
  payload size. PostgreSQL setup, active-gather packing, and SQL execution
  dominate the measured loop.

## D. Productization Assessment

Productization should proceed in one engineering phase, not in another broad
research phase.

Recommended status:

- `green`: proceed to a focused SQL/storage prototype;
- `yellow`: expose only as experimental or internal-facing until crash,
  recovery, and lifecycle tests are complete;
- `red`: do not promise a stable user-facing BM25v index yet.

Required gates before a product release:

1. Define one narrow SQL API for creating and querying a BM25v index. Avoid
   exposing research knobs such as prefix multipliers, source scheduler
   variants, and diagnostic fixture controls.
2. Store generations through PostgreSQL-managed storage with a clear cleanup
   and recovery story. The index-relation prototype is the current best
   direction, but it still needs free-list/cleanup, replication, and base
   backup validation.
3. Add crash/cancel tests for generation publish, aborted rebuild, interrupted
   background maintenance, and stale generation cleanup.
4. Validate recall and latency on larger standard fixtures and on a local
   copy of the real Commons workload after the SQL API exists.
5. Compare BM25v against the current product baseline: field-aware BM25 plus
   vector candidates plus C-backed hybrid fusion.
6. Keep VectorChord optional at the extension boundary. BM25v can use
   VectorChord/rabitq8 as the high-performance vector source, but core
   packaging should still have a stable fallback path.

Current storage smoke coverage already includes generation MVCC,
generation-crash recovery, index-relation storage, and index-relation crash
recovery. That is sufficient for prototype confidence, but not yet sufficient
for product release because cancel, cleanup, replication, and base-backup
behavior are still unproven.

## Productization Recommendation

The next concrete milestone should be:

```text
BM25v experimental SQL prototype:
single index definition, Snowflake 256 fixtures, rabitq8 candidate source,
VU5 compact-proof overlay, exact fused rerank, crash-safe generation publish.
```

Do not spend the next phase mainly on more threshold scheduler tuning. The
data says the engine is good enough to justify SQL integration work, and the
highest-value risks now live at the product boundary.

## Evidence Artifacts

- `docs/performance/data/diagnostics/bm25v-preproduct-embedding-balanced2k-20260513.json`
- `docs/performance/data/diagnostics/bm25v-preproduct-rabitq8-ann-balanced2k-20260513.json`
- `docs/performance/data/diagnostics/bm25v-preproduct-vu5-prefix1-5k-q0-4.json`
- `docs/performance/data/diagnostics/bm25v-preproduct-vu5-prefix1-5k-q0-24-perf.json`
- `docs/performance/data/diagnostics/bm25v-phase9-vu5-prefix-overlay-5k-q0-24-perf.json`
"""


def main() -> None:
    args = parse_args()
    report = render_report(
        embedding=load_json(args.embedding),
        ann=load_json(args.ann),
        prefix1_correctness=load_json(args.prefix1_correctness),
        prefix1_perf=load_json(args.prefix1_perf),
        prefix8_perf=load_json(args.prefix8_perf),
    )
    args.output.write_text(report, encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
