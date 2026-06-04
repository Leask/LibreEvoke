#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1',
)
DEFAULT_OUTPUT_DIR = Path(
    '/home/huoju/leask/runs/ii42-m160a-pae-geometry-probes-v1',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Build a PAE-style retrieval geometry probe matrix from M160A '
            'full-corpus eval artifacts.'
        ),
    )
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--top-k', type=int, default=100)
    parser.add_argument(
        '--checkpoint',
        action='append',
        default=[],
        metavar='NAME=DIR',
        help=(
            'Checkpoint eval directory. May be repeated. If omitted, all '
            'subdirectories under --eval-root with ranking/eval artifacts are '
            'used.'
        ),
    )
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def ranking_ids(ranking: Sequence[Sequence[Any]], *, top_k: int) -> list[str]:
    return [str(row[0]) for row in ranking[:top_k]]


def rank_map(ranking: Sequence[Sequence[Any]], *, top_k: int) -> dict[str, int]:
    return {
        str(row[0]): index
        for index, row in enumerate(ranking[:top_k], start=1)
    }


def first_hit_rank(ranked: Sequence[str], relevant: set[str]) -> int | None:
    for index, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return index
    return None


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return 'miss'
    if rank <= 10:
        return '001_010'
    if rank <= 20:
        return '011_020'
    if rank <= 50:
        return '021_050'
    if rank <= 100:
        return '051_100'
    return 'beyond'


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def safe_rate(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 3 or len(left) != len(right):
        return None
    left_mean = mean(left)
    right_mean = mean(right)
    numerator = sum(
        (x - left_mean) * (y - right_mean)
        for x, y in zip(left, right)
    )
    left_var = sum((x - left_mean) ** 2 for x in left)
    right_var = sum((y - right_mean) ** 2 for y in right)
    denom = math.sqrt(left_var * right_var)
    if denom <= 1.0e-12:
        return None
    return numerator / denom


def spearman_rank_correlation(
    left: dict[str, int],
    right: dict[str, int],
    *,
    universe: set[str],
    absent_rank: int,
) -> float | None:
    if len(universe) < 3:
        return None
    left_ranks = [float(left.get(doc_id, absent_rank)) for doc_id in universe]
    right_ranks = [float(right.get(doc_id, absent_rank)) for doc_id in universe]
    return pearson(left_ranks, right_ranks)


def pairwise_inversion_rate(
    left: dict[str, int],
    right: dict[str, int],
    *,
    docs: Sequence[str],
) -> float | None:
    if len(docs) < 3:
        return None
    inversions = 0
    pairs = 0
    for i, doc_a in enumerate(docs):
        for doc_b in docs[i + 1:]:
            left_delta = left[doc_a] - left[doc_b]
            right_delta = right[doc_a] - right[doc_b]
            if left_delta == 0 or right_delta == 0:
                continue
            pairs += 1
            if left_delta * right_delta < 0:
                inversions += 1
    if pairs == 0:
        return None
    return inversions / pairs


def source_hit(ids: set[str], relevant: set[str]) -> bool:
    return bool(ids & relevant)


def summarize_rankings(path: Path, *, top_k: int) -> dict[str, Any]:
    first_hit_buckets: dict[str, Counter[str]] = {
        'sae': Counter(),
        'bm25_sae_score_fusion': Counter(),
    }
    totals: Counter[str] = Counter()
    overlap_rows: dict[str, list[float]] = {
        'dense_sae_jaccard': [],
        'dense_bm25_sae_jaccard': [],
        'bm25_dense_bm25_sae_jaccard': [],
    }
    rank_rows: dict[str, list[float]] = {
        'dense_sae_spearman_union': [],
        'dense_sae_spearman_overlap': [],
        'dense_bm25_sae_spearman_union': [],
        'dense_bm25_sae_spearman_overlap': [],
        'dense_sae_pairwise_inversion': [],
        'dense_bm25_sae_pairwise_inversion': [],
    }
    first_positive_rank_delta: dict[str, list[float]] = {
        'dense_vs_sae_abs_delta': [],
        'dense_vs_bm25_sae_abs_delta': [],
    }

    for row in read_jsonl(path):
        relevant = {str(doc_id) for doc_id in row.get('relevant') or []}
        if not relevant:
            continue

        rankings = {
            source: ranking_ids(row.get(source) or [], top_k=top_k)
            for source in (
                'bm25',
                'dense',
                'bm25_dense_score_fusion',
                'sae',
                'bm25_sae_score_fusion',
            )
        }
        ranks = {
            source: rank_map(row.get(source) or [], top_k=top_k)
            for source in rankings
        }
        sets = {source: set(ids) for source, ids in rankings.items()}
        totals['queries'] += 1
        totals['relevant_docs'] += len(relevant)

        for source in rankings:
            relevant_hits = len(sets[source] & relevant)
            totals[f'{source}_relevant_hits'] += relevant_hits
            totals[f'{source}_query_hits'] += int(relevant_hits > 0)

        dense_hit = source_hit(sets['dense'], relevant)
        sae_hit = source_hit(sets['sae'], relevant)
        bm25_sae_hit = source_hit(sets['bm25_sae_score_fusion'], relevant)
        bm25_dense_hit = source_hit(sets['bm25_dense_score_fusion'], relevant)
        totals['dense_hit_sae_miss_queries'] += int(dense_hit and not sae_hit)
        totals['dense_hit_bm25_sae_miss_queries'] += int(
            dense_hit and not bm25_sae_hit
        )
        totals['bm25_dense_hit_bm25_sae_miss_queries'] += int(
            bm25_dense_hit and not bm25_sae_hit
        )
        totals['sae_hit_dense_miss_queries'] += int(sae_hit and not dense_hit)
        totals['bm25_sae_hit_dense_miss_queries'] += int(
            bm25_sae_hit and not dense_hit
        )

        dense_relevant = sets['dense'] & relevant
        bm25_dense_relevant = sets['bm25_dense_score_fusion'] & relevant
        totals['dense_positive_preserved_by_sae'] += len(
            dense_relevant & sets['sae']
        )
        totals['dense_positive_preserved_by_bm25_sae'] += len(
            dense_relevant & sets['bm25_sae_score_fusion']
        )
        totals['bm25_dense_positive_preserved_by_bm25_sae'] += len(
            bm25_dense_relevant & sets['bm25_sae_score_fusion']
        )

        first_dense = first_hit_rank(rankings['dense'], relevant)
        first_sae = first_hit_rank(rankings['sae'], relevant)
        first_bm25_sae = first_hit_rank(
            rankings['bm25_sae_score_fusion'],
            relevant,
        )
        first_hit_buckets['sae'][rank_bucket(first_sae)] += 1
        first_hit_buckets['bm25_sae_score_fusion'][
            rank_bucket(first_bm25_sae)
        ] += 1
        if first_dense is not None and first_sae is not None:
            first_positive_rank_delta['dense_vs_sae_abs_delta'].append(
                abs(float(first_dense - first_sae)),
            )
        if first_dense is not None and first_bm25_sae is not None:
            first_positive_rank_delta['dense_vs_bm25_sae_abs_delta'].append(
                abs(float(first_dense - first_bm25_sae)),
            )

        overlap_rows['dense_sae_jaccard'].append(
            jaccard(sets['dense'], sets['sae']),
        )
        overlap_rows['dense_bm25_sae_jaccard'].append(
            jaccard(sets['dense'], sets['bm25_sae_score_fusion']),
        )
        overlap_rows['bm25_dense_bm25_sae_jaccard'].append(
            jaccard(
                sets['bm25_dense_score_fusion'],
                sets['bm25_sae_score_fusion'],
            ),
        )

        dense_sae_union = sets['dense'] | sets['sae']
        dense_bm25_sae_union = sets['dense'] | sets['bm25_sae_score_fusion']
        dense_sae_overlap = sorted(sets['dense'] & sets['sae'])
        dense_bm25_sae_overlap = sorted(
            sets['dense'] & sets['bm25_sae_score_fusion']
        )
        for key, value in (
            (
                'dense_sae_spearman_union',
                spearman_rank_correlation(
                    ranks['dense'],
                    ranks['sae'],
                    universe=dense_sae_union,
                    absent_rank=top_k + 1,
                ),
            ),
            (
                'dense_sae_spearman_overlap',
                spearman_rank_correlation(
                    ranks['dense'],
                    ranks['sae'],
                    universe=set(dense_sae_overlap),
                    absent_rank=top_k + 1,
                ),
            ),
            (
                'dense_bm25_sae_spearman_union',
                spearman_rank_correlation(
                    ranks['dense'],
                    ranks['bm25_sae_score_fusion'],
                    universe=dense_bm25_sae_union,
                    absent_rank=top_k + 1,
                ),
            ),
            (
                'dense_bm25_sae_spearman_overlap',
                spearman_rank_correlation(
                    ranks['dense'],
                    ranks['bm25_sae_score_fusion'],
                    universe=set(dense_bm25_sae_overlap),
                    absent_rank=top_k + 1,
                ),
            ),
            (
                'dense_sae_pairwise_inversion',
                pairwise_inversion_rate(
                    ranks['dense'],
                    ranks['sae'],
                    docs=dense_sae_overlap,
                ),
            ),
            (
                'dense_bm25_sae_pairwise_inversion',
                pairwise_inversion_rate(
                    ranks['dense'],
                    ranks['bm25_sae_score_fusion'],
                    docs=dense_bm25_sae_overlap,
                ),
            ),
        ):
            if value is not None:
                rank_rows[key].append(value)

    query_count = max(1, totals['queries'])
    dense_hits = totals['dense_relevant_hits']
    bm25_dense_hits = totals['bm25_dense_score_fusion_relevant_hits']
    summary = {
        'first_hit_buckets': {
            source: dict(sorted(counter.items()))
            for source, counter in first_hit_buckets.items()
        },
        'gsq_r': {
            'bm25_sae_query_hit_rate': safe_rate(
                totals['bm25_sae_score_fusion_query_hits'],
                query_count,
            ),
            'dense_hit_bm25_sae_miss_rate': safe_rate(
                totals['dense_hit_bm25_sae_miss_queries'],
                query_count,
            ),
            'dense_hit_sae_miss_rate': safe_rate(
                totals['dense_hit_sae_miss_queries'],
                query_count,
            ),
            'sae_query_hit_rate': safe_rate(
                totals['sae_query_hits'],
                query_count,
            ),
        },
        'dense_geometry_preservation': {
            **{key: mean(value) for key, value in overlap_rows.items()},
            **{key: mean(value) for key, value in rank_rows.items()},
            'dense_positive_preservation_by_sae': safe_rate(
                totals['dense_positive_preserved_by_sae'],
                dense_hits,
            ),
            'dense_positive_preservation_by_bm25_sae': safe_rate(
                totals['dense_positive_preserved_by_bm25_sae'],
                dense_hits,
            ),
            'bm25_dense_positive_preservation_by_bm25_sae': safe_rate(
                totals['bm25_dense_positive_preserved_by_bm25_sae'],
                bm25_dense_hits,
            ),
            'dense_vs_sae_first_positive_abs_rank_delta': mean(
                first_positive_rank_delta['dense_vs_sae_abs_delta'],
            ),
            'dense_vs_bm25_sae_first_positive_abs_rank_delta': mean(
                first_positive_rank_delta['dense_vs_bm25_sae_abs_delta'],
            ),
        },
        'totals': dict(sorted(totals.items())),
    }
    return summary


def checkpoint_dirs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.checkpoint:
        output = []
        for item in args.checkpoint:
            if '=' not in item:
                raise ValueError(f'--checkpoint must be NAME=DIR: {item}')
            name, path = item.split('=', 1)
            output.append((name, Path(path)))
        return output

    rows = []
    for path in sorted(args.eval_root.iterdir()):
        if not path.is_dir():
            continue
        if (
            (path / 'm110_full_corpus_index_eval.json').exists()
            and (path / 'm110_full_corpus_rankings.jsonl').exists()
        ):
            rows.append((path.name, path))
    return rows


def metric_at(payload: dict[str, Any], source: str, metric: str) -> float:
    return float(payload.get('metrics', {}).get(source, {}).get(metric, 0.0))


def compact_row(
    name: str,
    eval_payload: dict[str, Any],
    taxonomy_summary: dict[str, Any],
    probe: dict[str, Any],
) -> dict[str, Any]:
    diagnostics = eval_payload.get('diagnostics', {}).get('sae', {})
    return {
        'checkpoint': name,
        'bm25_sae_map100': metric_at(
            eval_payload,
            'bm25_sae_score_fusion',
            'map@100',
        ),
        'bm25_sae_mrr20': metric_at(
            eval_payload,
            'bm25_sae_score_fusion',
            'mrr@20',
        ),
        'bm25_sae_ndcg10': metric_at(
            eval_payload,
            'bm25_sae_score_fusion',
            'ndcg@10',
        ),
        'bm25_sae_recall100': metric_at(
            eval_payload,
            'bm25_sae_score_fusion',
            'recall@100',
        ),
        'candidate_hit_score_low': int(
            taxonomy_summary.get('candidate_hit_score_low', 0)
        ),
        'dense_hit_bm25_sae_miss_rate': probe['gsq_r'][
            'dense_hit_bm25_sae_miss_rate'
        ],
        'dense_positive_preservation_by_bm25_sae': probe[
            'dense_geometry_preservation'
        ]['dense_positive_preservation_by_bm25_sae'],
        'dense_vs_bm25_sae_jaccard': probe['dense_geometry_preservation'][
            'dense_bm25_sae_jaccard'
        ],
        'dense_vs_bm25_sae_pairwise_inversion': probe[
            'dense_geometry_preservation'
        ]['dense_bm25_sae_pairwise_inversion'],
        'dense_vs_bm25_sae_spearman_union': probe[
            'dense_geometry_preservation'
        ]['dense_bm25_sae_spearman_union'],
        'sae_accumulator_entries': float(
            diagnostics.get('accumulator_entries', 0.0)
        ),
        'sae_postings_touched': float(diagnostics.get('postings_touched', 0.0)),
        'sae_recall100': metric_at(eval_payload, 'sae', 'recall@100'),
        'sae_mrr20': metric_at(eval_payload, 'sae', 'mrr@20'),
    }


def best_by(rows: Sequence[dict[str, Any]], key: str) -> dict[str, Any]:
    return max(rows, key=lambda row: float(row.get(key, 0.0)))


def build_markdown(payload: dict[str, Any]) -> str:
    rows = payload['matrix']
    lines = [
        '# M160A PAE-Style Geometry Probe Results',
        '',
        f"Eval root: `{payload['config']['eval_root']}`",
        '',
        '## Full Eval Recap',
        '',
        '| Checkpoint | BM25+SAE R@100 | MRR@20 | NDCG@10 | MAP@100 | SAE R@100 |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for row in rows:
        lines.append(
            f"| `{row['checkpoint']}` | "
            f"{row['bm25_sae_recall100']:.4f} | "
            f"{row['bm25_sae_mrr20']:.4f} | "
            f"{row['bm25_sae_ndcg10']:.4f} | "
            f"{row['bm25_sae_map100']:.4f} | "
            f"{row['sae_recall100']:.4f} |",
        )

    lines.extend([
        '',
        '## GSQ-R',
        '',
        '| Checkpoint | dense-hit / BM25+SAE-miss | Dense positives preserved | Candidate-hit score-low |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            f"| `{row['checkpoint']}` | "
            f"{row['dense_hit_bm25_sae_miss_rate']:.4f} | "
            f"{row['dense_positive_preservation_by_bm25_sae']:.4f} | "
            f"{row['candidate_hit_score_low']} |",
        )

    lines.extend([
        '',
        '## Dense Geometry Preservation',
        '',
        '| Checkpoint | Dense/BM25+SAE Jaccard | Spearman union | Pairwise inversion |',
        '| --- | ---: | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            f"| `{row['checkpoint']}` | "
            f"{row['dense_vs_bm25_sae_jaccard']:.4f} | "
            f"{row['dense_vs_bm25_sae_spearman_union']:.4f} | "
            f"{row['dense_vs_bm25_sae_pairwise_inversion']:.4f} |",
        )

    lines.extend([
        '',
        '## P2 Utilization/Fanout',
        '',
        '| Checkpoint | SAE postings touched | SAE accumulator entries |',
        '| --- | ---: | ---: |',
    ])
    for row in rows:
        lines.append(
            f"| `{row['checkpoint']}` | "
            f"{row['sae_postings_touched']:.0f} | "
            f"{row['sae_accumulator_entries']:.0f} |",
        )

    lines.extend([
        '',
        '## Reading',
        '',
    ])
    lines.extend(f"- {item}" for item in payload['interpretation'])
    lines.extend([
        '',
        '## Limits',
        '',
        '- This run is a rankings-artifact probe over the fixed-profile full eval. It does not recompute atom-level shared contribution, eRank atom entropy, or deep SAE@1000 coverage.',
        '- The result is enough to compare stage endpoints on GSQ-R and rank geometry. Atom utility and deep coverage remain follow-up probes if this matrix leaves ambiguity.',
        '',
    ])
    return '\n'.join(lines)


def build_interpretation(rows: Sequence[dict[str, Any]]) -> list[str]:
    best_mrr = best_by(rows, 'bm25_sae_mrr20')
    best_recall = best_by(rows, 'bm25_sae_recall100')
    best_map = best_by(rows, 'bm25_sae_map100')
    best_preservation = best_by(rows, 'dense_positive_preservation_by_bm25_sae')
    lowest_inversion = min(
        rows,
        key=lambda row: float(row['dense_vs_bm25_sae_pairwise_inversion']),
    )
    lowest_fanout = min(rows, key=lambda row: float(row['sae_postings_touched']))
    return [
        (
            f"`{best_mrr['checkpoint']}` has the strongest ranking geometry "
            f"by BM25+SAE MRR@20 ({best_mrr['bm25_sae_mrr20']:.4f})."
        ),
        (
            f"`{best_recall['checkpoint']}` has the highest broad recall "
            f"by BM25+SAE R@100 ({best_recall['bm25_sae_recall100']:.4f})."
        ),
        (
            f"`{best_map['checkpoint']}` has the best aggregate precision "
            f"by MAP@100 ({best_map['bm25_sae_map100']:.4f})."
        ),
        (
            f"`{best_preservation['checkpoint']}` preserves the largest share "
            'of dense-hit positives inside BM25+SAE top100 '
            f"({best_preservation['dense_positive_preservation_by_bm25_sae']:.4f})."
        ),
        (
            f"`{lowest_inversion['checkpoint']}` has the lowest dense-vs-fused "
            'pairwise rank inversion rate among shared top100 docs '
            f"({lowest_inversion['dense_vs_bm25_sae_pairwise_inversion']:.4f})."
        ),
        (
            f"`{lowest_fanout['checkpoint']}` has the lowest sparse fanout in "
            f"this profile ({lowest_fanout['sae_postings_touched']:.0f} "
            'postings touched).'
        ),
    ]


def main() -> int:
    args = parse_args()
    checkpoints = checkpoint_dirs(args)
    if not checkpoints:
        raise SystemExit(f'no checkpoint eval artifacts found under {args.eval_root}')

    per_checkpoint: dict[str, Any] = {}
    matrix = []
    manifest = {}
    for name, directory in checkpoints:
        eval_path = directory / 'm110_full_corpus_index_eval.json'
        rankings_path = directory / 'm110_full_corpus_rankings.jsonl'
        taxonomy_path = directory / 'bm25sae_miss_taxonomy.json'
        if not eval_path.exists() or not rankings_path.exists():
            raise FileNotFoundError(f'missing eval/rankings in {directory}')

        eval_payload = read_json(eval_path)
        taxonomy_payload = read_json(taxonomy_path) if taxonomy_path.exists() else {}
        taxonomy_summary = taxonomy_payload.get('summary') or {}
        rankings_probe = summarize_rankings(rankings_path, top_k=args.top_k)
        checkpoint_payload = {
            'config': {
                'directory': str(directory),
                'eval_path': str(eval_path),
                'rankings_path': str(rankings_path),
                'taxonomy_path': str(taxonomy_path)
                if taxonomy_path.exists()
                else None,
                'top_k': args.top_k,
            },
            'eval_config': eval_payload.get('config', {}),
            'full_eval_metrics': eval_payload.get('metrics', {}),
            'miss_taxonomy_summary': taxonomy_summary,
            'probe': rankings_probe,
        }
        per_checkpoint[name] = checkpoint_payload
        manifest[name] = {
            'checkpoint': eval_payload.get('config', {}).get('checkpoint'),
            'eval_dir': str(directory),
            'rankings': str(rankings_path),
        }
        matrix.append(
            compact_row(name, eval_payload, taxonomy_summary, rankings_probe)
        )

        per_dir = args.output_dir / 'per_checkpoint' / name
        write_json(per_dir / 'pae_geometry_probe.json', checkpoint_payload)

    matrix = sorted(matrix, key=lambda row: row['checkpoint'])
    payload = {
        'config': {
            'eval_root': str(args.eval_root),
            'output_dir': str(args.output_dir),
            'top_k': args.top_k,
        },
        'checkpoint_manifest': manifest,
        'interpretation': build_interpretation(matrix),
        'matrix': matrix,
    }
    write_json(args.output_dir / 'checkpoint_manifest.json', manifest)
    write_json(args.output_dir / 'geometry_matrix.json', payload)
    (args.output_dir / 'geometry_matrix.md').write_text(
        build_markdown(payload),
        encoding='utf-8',
    )
    print(
        json.dumps(
            {
                'checkpoints': [name for name, _directory in checkpoints],
                'matrix': matrix,
                'output_dir': str(args.output_dir),
            },
            indent=2,
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
