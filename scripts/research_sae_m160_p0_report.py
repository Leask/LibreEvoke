#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Sequence


DEFAULT_EVAL_ROOT = Path('/home/huoju/leask/runs/ii42-m160a-next-fixed-eval-v1')
DEFAULT_GEOMETRY_ROOT = Path('/home/huoju/leask/runs/ii42-m160a-next-geometry-v1')
MODEL_ORDER = [
    'simple_c6',
    'b2-recall020',
    'b2-recall020-broad-step12000',
    'b2-finalhard005',
    'b2-saehard010',
    'b2-recall050-teacherkl005',
]
SAE_MODELS = set(MODEL_ORDER)
RANKING_SOURCES = [
    'bm25',
    'dense',
    'bm25_dense_score_fusion',
    'bm25_dense_rrf',
    'sae',
    'bm25_sae_score_fusion',
    'bm25_sae_rrf',
]
MAIN_METRICS = ['mrr@20', 'map@100', 'ndcg@10', 'recall@100']


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build the II-42 M160A P0 determinism/bootstrap report.',
    )
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--geometry-root', type=Path, default=DEFAULT_GEOMETRY_ROOT)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=16042)
    parser.add_argument(
        '--extra-eval',
        action='append',
        default=[],
        metavar='NAME=PATH',
        help='Additional eval directory to include.',
    )
    parser.add_argument(
        '--dense-depth-rankings',
        type=Path,
        default=None,
        help='Optional dense top1000 rankings JSONL for SAE R@1000 deltas.',
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def canonical_hash(payload: Any) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(',', ':')))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def ranking_hash(rows: Sequence[dict[str, Any]]) -> str:
    canonical = []
    for row in sorted(rows, key=lambda item: str(item.get('query_id'))):
        out: dict[str, Any] = {
            'query_id': str(row.get('query_id')),
            'relevant': sorted(str(value) for value in row.get('relevant', [])),
        }
        for source in RANKING_SOURCES:
            out[source] = [
                [str(doc_id), float(score)]
                for doc_id, score in row.get(source, [])
            ]
        canonical.append(out)
    return canonical_hash(canonical)


def recall_for_ranked(ranked: Sequence[str], relevant: set[str], *, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def query_metrics(ranking: Sequence[Sequence[Any]], relevant: set[str]) -> dict[str, float]:
    ranked = [str(row[0]) for row in ranking]
    rel_count = max(1, len(relevant))
    out: dict[str, float] = {
        'recall@100': recall_for_ranked(ranked, relevant, k=100),
    }
    rr = 0.0
    for index, doc_id in enumerate(ranked[:20], start=1):
        if doc_id in relevant:
            rr = 1.0 / index
            break
    out['mrr@20'] = rr
    hits_so_far = 0.0
    precision_sum = 0.0
    for index, doc_id in enumerate(ranked[:100], start=1):
        if doc_id in relevant:
            hits_so_far += 1.0
            precision_sum += hits_so_far / index
    out['map@100'] = precision_sum / rel_count
    dcg = 0.0
    for index, doc_id in enumerate(ranked[:10], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(index + 1)
    ideal = sum(
        1.0 / math.log2(index + 1)
        for index in range(1, min(len(relevant), 10) + 1)
    )
    out['ndcg@10'] = dcg / ideal if ideal > 0.0 else 0.0
    return out


def source_series(rows: Sequence[dict[str, Any]], source: str, metric: str) -> list[float]:
    values = []
    for row in rows:
        relevant = {str(value) for value in row.get('relevant', [])}
        values.append(query_metrics(row.get(source, []), relevant)[metric])
    return values


def mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return sum(float(value) for value in values) / len(values)


def percentile(sorted_values: Sequence[float], q: float) -> float | None:
    if not sorted_values:
        return None
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    samples: int,
    rng: random.Random,
) -> dict[str, float | None]:
    if not values:
        return {'mean': None, 'ci_low': None, 'ci_high': None}
    n = len(values)
    means = []
    for _ in range(samples):
        total = 0.0
        for _index in range(n):
            total += float(values[rng.randrange(n)])
        means.append(total / n)
    means.sort()
    return {
        'mean': mean(values),
        'ci_low': percentile(means, 0.025),
        'ci_high': percentile(means, 0.975),
    }


def paired_delta(
    left: Sequence[float],
    right: Sequence[float],
    *,
    samples: int,
    rng: random.Random,
) -> dict[str, float | None]:
    if not left or not right or len(left) != len(right):
        return {'mean': None, 'ci_low': None, 'ci_high': None}
    return bootstrap_mean_ci(
        [float(a) - float(b) for a, b in zip(left, right)],
        samples=samples,
        rng=rng,
    )


def discover_eval_dirs(eval_root: Path, extras: Sequence[str]) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = defaultdict(list)
    for model in MODEL_ORDER:
        model_root = eval_root / model
        if (model_root / 'm110_full_corpus_index_eval.json').exists():
            found[model].append(model_root)
        if model_root.exists():
            for child in sorted(model_root.iterdir()):
                if (child / 'm110_full_corpus_index_eval.json').exists():
                    found[model].append(child)
    for item in extras:
        if '=' not in item:
            raise ValueError(f'--extra-eval must be NAME=PATH, got {item}')
        name, raw_path = item.split('=', 1)
        found[name].append(Path(raw_path))
    return dict(found)


def tie_diagnostics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    output = {}
    for source in RANKING_SOURCES:
        adjacent_equal = 0
        max_group = 0
        query_count = 0
        for row in rows:
            ranking = row.get(source, [])
            if not ranking:
                continue
            query_count += 1
            group = 1
            local_max = 1
            previous = None
            for _doc_id, score in ranking:
                if previous is not None and float(score) == float(previous):
                    adjacent_equal += 1
                    group += 1
                else:
                    local_max = max(local_max, group)
                    group = 1
                previous = score
            local_max = max(local_max, group)
            max_group = max(max_group, local_max)
        output[source] = {
            'adjacent_equal_score_pairs': adjacent_equal,
            'max_equal_score_group': max_group,
            'queries_with_ranking': query_count,
        }
    return output


def eval_summary(name: str, path: Path) -> dict[str, Any]:
    eval_path = path / 'm110_full_corpus_index_eval.json'
    rankings_path = path / 'm110_full_corpus_rankings.jsonl'
    payload = read_json(eval_path)
    rows = read_jsonl(rankings_path) if rankings_path.exists() else []
    semantic_config = dict(payload.get('config') or {})
    semantic_config.pop('output_dir', None)
    per_source_count = {
        source: sum(len(row.get(source, [])) for row in rows)
        for source in RANKING_SOURCES
    }
    return {
        'config_hash': canonical_hash({
            'config': semantic_config,
            'effective_profile': payload.get('effective_profile') or {},
        }),
        'data': payload.get('data') or {},
        'diagnostics': payload.get('diagnostics') or {},
        'eval_path': str(eval_path),
        'metric_json_hash': canonical_hash(payload.get('metrics') or {}),
        'metrics': payload.get('metrics') or {},
        'model': name,
        'num_docs': (payload.get('data') or {}).get('documents_with_embeddings'),
        'num_queries': (payload.get('data') or {}).get(
            'queries_with_embedding_and_relevance',
            len(rows),
        ),
        'num_ranked_docs': sum(per_source_count.values()),
        'num_ranked_docs_by_source': per_source_count,
        'path': str(path),
        'ranking_file_hash': file_sha256(rankings_path) if rankings_path.exists() else None,
        'ranking_hash': ranking_hash(rows) if rows else None,
        'rankings_path': str(rankings_path) if rankings_path.exists() else None,
        'tie_diagnostics': tie_diagnostics(rows) if rows else {},
    }


def deterministic_summary(evals: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for name, rows in evals.items():
        out[name] = {
            'config_hashes': sorted({row['config_hash'] for row in rows}),
            'metric_json_hashes': sorted({row['metric_json_hash'] for row in rows}),
            'ranking_hashes': sorted(
                {row['ranking_hash'] for row in rows if row.get('ranking_hash')}
            ),
            'repeat_count': len(rows),
            'stable_config_hash': len({row['config_hash'] for row in rows}) == 1,
            'stable_metric_json_hash': len({row['metric_json_hash'] for row in rows}) == 1,
            'stable_ranking_hash': (
                len({row['ranking_hash'] for row in rows if row.get('ranking_hash')}) == 1
            ),
        }
    return out


def load_followup_series(path: Path | None) -> dict[str, list[float]]:
    if path is None or not path.exists():
        return {}
    payload = read_json(path)
    rows = (payload.get('deep_coverage') or {}).get('per_query') or []
    series: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if key.startswith('sae_recall@'):
                series[key].append(float(value))
    return dict(series)


def followup_path(geometry_root: Path, model: str) -> Path:
    return geometry_root / 'followup' / model / 'm160_followup_geometry_probe.json'


def build_bootstrap(
    eval_dirs: dict[str, list[Path]],
    geometry_root: Path,
    *,
    dense_depth_rankings: Path | None,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed)
    reference_rows: dict[str, list[dict[str, Any]]] = {}
    for name, paths in eval_dirs.items():
        if paths:
            ranking_path = paths[0] / 'm110_full_corpus_rankings.jsonl'
            if ranking_path.exists():
                reference_rows[name] = read_jsonl(ranking_path)

    broad_name = 'b2-recall020-broad-step12000'
    broad_rows = reference_rows.get(broad_name)
    dense_depth_rows = read_jsonl(dense_depth_rankings) if dense_depth_rankings else None
    dense_depth_by_query = {
        str(row.get('query_id')): row
        for row in dense_depth_rows or []
    }

    out: dict[str, Any] = {}
    for name, rows in reference_rows.items():
        primary_source = (
            'dense' if name == 'dense-only'
            else 'bm25_dense_score_fusion' if name == 'bm25+dense'
            else 'bm25_sae_score_fusion'
        )
        model_out: dict[str, Any] = {}
        for metric in MAIN_METRICS:
            values = source_series(rows, primary_source, metric)
            dense_values = source_series(rows, 'dense', metric)
            broad_values = (
                source_series(broad_rows, 'bm25_sae_score_fusion', metric)
                if broad_rows is not None else []
            )
            model_out[metric] = {
                'value': bootstrap_mean_ci(values, samples=samples, rng=rng),
                'paired_delta_vs_dense': paired_delta(
                    values,
                    dense_values,
                    samples=samples,
                    rng=rng,
                ),
                'paired_delta_vs_broad12000': paired_delta(
                    values,
                    broad_values,
                    samples=samples,
                    rng=rng,
                ),
                'source': primary_source,
            }
        x_source = 'dense' if name in {'dense-only', 'bm25+dense'} else 'sae'
        x_values = source_series(rows, x_source, 'recall@100')
        dense_values = source_series(rows, 'dense', 'recall@100')
        broad_x_values = (
            source_series(broad_rows, 'sae', 'recall@100')
            if broad_rows is not None else []
        )
        model_out['x_recall@100'] = {
            'value': bootstrap_mean_ci(x_values, samples=samples, rng=rng),
            'paired_delta_vs_dense': paired_delta(
                x_values,
                dense_values,
                samples=samples,
                rng=rng,
            ),
            'paired_delta_vs_broad12000': paired_delta(
                x_values,
                broad_x_values,
                samples=samples,
                rng=rng,
            ),
            'source': x_source,
        }
        followup = load_followup_series(followup_path(geometry_root, name))
        if 'sae_recall@1000' in followup:
            sae1000 = followup['sae_recall@1000']
            dense1000 = []
            if dense_depth_by_query:
                for row in rows:
                    dense_row = dense_depth_by_query.get(str(row.get('query_id')))
                    if dense_row is None:
                        dense1000 = []
                        break
                    relevant = {str(value) for value in row.get('relevant', [])}
                    dense_ranked = [
                        str(item[0])
                        for item in dense_row.get('dense', [])
                    ]
                    dense1000.append(
                        recall_for_ranked(dense_ranked, relevant, k=1000)
                    )
            broad1000 = load_followup_series(
                followup_path(geometry_root, broad_name),
            ).get('sae_recall@1000', [])
            model_out['sae_recall@1000'] = {
                'value': bootstrap_mean_ci(sae1000, samples=samples, rng=rng),
                'paired_delta_vs_dense': paired_delta(
                    sae1000,
                    dense1000,
                    samples=samples,
                    rng=rng,
                ),
                'paired_delta_vs_broad12000': paired_delta(
                    sae1000,
                    broad1000,
                    samples=samples,
                    rng=rng,
                ),
                'source': str(followup_path(geometry_root, name)),
            }
        out[name] = model_out
    return out


def metric_value(metrics: dict[str, Any], source: str, metric: str) -> float | None:
    value = (metrics.get(source) or {}).get(metric)
    return float(value) if value is not None else None


def comparison_table(evals: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    if evals:
        first = next(iter(evals.values()))[0]
        rows.extend([
            table_row('dense-only', first, primary='dense', x_source='dense'),
            table_row(
                'bm25+dense',
                first,
                primary='bm25_dense_score_fusion',
                x_source='dense',
            ),
        ])
    for name in MODEL_ORDER:
        if name in evals:
            rows.append(
                table_row(
                    name,
                    evals[name][0],
                    primary='bm25_sae_score_fusion',
                    x_source='sae',
                ),
            )
    return rows


def table_row(name: str, summary: dict[str, Any], *, primary: str, x_source: str) -> dict[str, Any]:
    metrics = summary.get('metrics') or {}
    diagnostics = summary.get('diagnostics') or {}
    cost = diagnostics.get('dense') if x_source == 'dense' else diagnostics.get('sae')
    return {
        'model': name,
        'bm25_x_map@100': metric_value(metrics, primary, 'map@100'),
        'bm25_x_mrr@20': metric_value(metrics, primary, 'mrr@20'),
        'bm25_x_ndcg@10': metric_value(metrics, primary, 'ndcg@10'),
        'bm25_x_recall@100': metric_value(metrics, primary, 'recall@100'),
        'serving_cost_proxy': cost,
        'x_map@100': metric_value(metrics, x_source, 'map@100'),
        'x_mrr@20': metric_value(metrics, x_source, 'mrr@20'),
        'x_recall@100': metric_value(metrics, x_source, 'recall@100'),
    }


def fmt(value: Any) -> str:
    if value is None:
        return ''
    if isinstance(value, float):
        return f'{value:.6f}'
    return str(value)


def build_markdown(payload: dict[str, Any]) -> str:
    lines = [
        '# II-42 M160A P0 Evaluation Hygiene Report',
        '',
        '## Determinism',
        '',
        '| model | repeats | stable config | stable metrics | stable rankings |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for name, row in payload['determinism'].items():
        lines.append(
            f'| `{name}` | {row["repeat_count"]} | '
            f'{row["stable_config_hash"]} | {row["stable_metric_json_hash"]} | '
            f'{row["stable_ranking_hash"]} |'
        )
    lines.extend([
        '',
        '## Same-Table Metrics',
        '',
        '| model | BM25+X MRR@20 | BM25+X MAP@100 | BM25+X NDCG@10 | BM25+X R@100 | X-only MRR@20 | X-only MAP@100 | X-only R@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ])
    for row in payload['comparison_table']:
        lines.append(
            f'| `{row["model"]}` | {fmt(row["bm25_x_mrr@20"])} | '
            f'{fmt(row["bm25_x_map@100"])} | {fmt(row["bm25_x_ndcg@10"])} | '
            f'{fmt(row["bm25_x_recall@100"])} | {fmt(row["x_mrr@20"])} | '
            f'{fmt(row["x_map@100"])} | {fmt(row["x_recall@100"])} |'
        )
    lines.extend([
        '',
        '## Gap Diagnosis',
        '',
    ])
    for item in payload['gap_diagnosis']:
        lines.append(f'- {item}')
    lines.extend([
        '',
        '## Bootstrap Notes',
        '',
        'Full bootstrap payload is in `p0_bootstrap_report.json`.',
    ])
    return '\n'.join(lines) + '\n'


def gap_diagnosis(table: Sequence[dict[str, Any]]) -> list[str]:
    by_name = {row['model']: row for row in table}
    broad = by_name.get('b2-recall020-broad-step12000')
    dense = by_name.get('dense-only')
    bm25_dense = by_name.get('bm25+dense')
    out = []
    if broad and dense:
        for label, broad_key, dense_key in [
            ('MRR@20', 'bm25_x_mrr@20', 'x_mrr@20'),
            ('MAP@100', 'bm25_x_map@100', 'x_map@100'),
            ('R@100', 'bm25_x_recall@100', 'x_recall@100'),
        ]:
            delta = (broad.get(broad_key) or 0.0) - (dense.get(dense_key) or 0.0)
            out.append(f'broad12000 BM25+SAE vs dense-only {label}: delta={delta:.6f}')
    if broad and bm25_dense:
        for label, key in [
            ('MRR@20', 'bm25_x_mrr@20'),
            ('MAP@100', 'bm25_x_map@100'),
            ('NDCG@10', 'bm25_x_ndcg@10'),
            ('R@100', 'bm25_x_recall@100'),
        ]:
            delta = (broad.get(key) or 0.0) - (bm25_dense.get(key) or 0.0)
            out.append(f'broad12000 BM25+SAE vs BM25+dense {label}: delta={delta:.6f}')
    return out


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or (args.eval_root / '_p0_report')
    eval_dirs = discover_eval_dirs(args.eval_root, args.extra_eval)
    evals = {
        name: [eval_summary(name, path) for path in paths]
        for name, paths in eval_dirs.items()
    }
    payload = {
        'bootstrap': build_bootstrap(
            eval_dirs,
            args.geometry_root,
            dense_depth_rankings=args.dense_depth_rankings,
            samples=args.bootstrap_samples,
            seed=args.seed,
        ),
        'comparison_table': comparison_table(evals),
        'determinism': deterministic_summary(evals),
        'evals': evals,
        'gap_diagnosis': [],
    }
    payload['gap_diagnosis'] = gap_diagnosis(payload['comparison_table'])
    write_json(output_dir / 'p0_bootstrap_report.json', payload)
    (output_dir / 'p0_bootstrap_report.md').write_text(
        build_markdown(payload),
        encoding='utf-8',
    )
    print(json.dumps({
        'markdown': str(output_dir / 'p0_bootstrap_report.md'),
        'json': str(output_dir / 'p0_bootstrap_report.json'),
        'models': sorted(evals),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
