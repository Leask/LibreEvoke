from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_m1930_bm25_semantic_complementarity import (  # noqa: E402
    aggregate_route,
    decide,
    evaluate_dataset,
    load_ranking_positions,
)


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )


def write_surface(
    root: Path,
    bm25_root: Path,
    dataset: str,
    *,
    route_ranks: dict[str, tuple[int | None, int | None]],
) -> None:
    query_id = f'beir15:{dataset}:q:q1'
    doc_ids = (
        f'beir15:{dataset}:d:d1',
        f'beir15:{dataset}:d:d2',
    )
    for route, ranks in route_ranks.items():
        write_jsonl(
            root / dataset / route / 'relevance-trace.jsonl',
            [{
                'query_id': query_id,
                'relevant_docs': [
                    {'doc_id': doc_ids[0], 'grade': 1.0, 'rank': ranks[0]},
                    {'doc_id': doc_ids[1], 'grade': 1.0, 'rank': ranks[1]},
                ],
            }],
        )
        summary = {
            'native_storage': {'total_bytes': 100 * 1024 * 1024},
            'summary': {
                'candidate_upper_bound': sum(
                    rank is not None and rank <= 1000
                    for rank in ranks
                ) / 2.0,
                'query_latency_ms': {'mean': 10.0, 'p95': 20.0},
                'recall_at_100': sum(
                    rank is not None and rank <= 100
                    for rank in ranks
                ) / 2.0,
            },
        }
        path = root / dataset / route / 'summary.json'
        path.write_text(json.dumps(summary), encoding='utf-8')
    write_jsonl(
        bm25_root / dataset / 'bm25_rankings.jsonl',
        [{
            'query_id': query_id,
            'doc_ids': [doc_ids[0], f'beir15:{dataset}:d:negative'],
            'scores': [2.0, 1.0],
        }],
    )
    manifest = {
        'query_count': 1,
        'elapsed_seconds': 0.01,
    }
    path = bm25_root / dataset / 'bm25_rankings.manifest.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')


def test_evaluate_dataset_measures_bm25_rescue(tmp_path: Path) -> None:
    semantic_root = tmp_path / 'semantic'
    bm25_root = tmp_path / 'bm25'
    ranks = {
        'p1': (1, 2),
        'm1914': (1, 2),
        'opensearch': (1, 2),
    }
    write_surface(semantic_root, bm25_root, 'fiqa', route_ranks=ranks)

    result = evaluate_dataset(
        'fiqa',
        semantic_root=semantic_root,
        bm25_root=bm25_root,
        bm25_storage_bytes=1024,
    )

    row = result['routes']['m1914']['depths']['100']
    assert row['pair_counts'] == {'both': 1, 'semantic_only': 1}
    assert row['bm25_recall'] == pytest.approx(0.5)
    assert row['semantic_recall'] == pytest.approx(1.0)
    assert row['union_recall'] == pytest.approx(1.0)
    assert row['conditional_bm25_miss_recovery'] == pytest.approx(1.0)


def test_decision_selects_passing_trainable_parent(tmp_path: Path) -> None:
    semantic_root = tmp_path / 'semantic'
    bm25_root = tmp_path / 'bm25'
    rows = []
    for dataset in ('a', 'b', 'c', 'd'):
        write_surface(
            semantic_root,
            bm25_root,
            dataset,
            route_ranks={
                'p1': (1, 2),
                'm1914': (1, 2),
                'opensearch': (1, None),
            },
        )
        rows.append(
            evaluate_dataset(
                dataset,
                semantic_root=semantic_root,
                bm25_root=bm25_root,
                bm25_storage_bytes=1024,
            )
        )
    macro = {
        route: aggregate_route(rows, route)
        for route in ('p1', 'm1914', 'opensearch')
    }

    result = decide(rows, macro)

    assert result['authorize_m1930b'] is True
    assert result['selected_trainable_parent'] == 'm1914'
    assert result['product_reference'] in {'p1', 'm1914'}


def test_relevance_mismatch_is_rejected(tmp_path: Path) -> None:
    semantic_root = tmp_path / 'semantic'
    bm25_root = tmp_path / 'bm25'
    ranks = {
        'p1': (1, 2),
        'm1914': (1, 2),
        'opensearch': (1, 2),
    }
    write_surface(semantic_root, bm25_root, 'fiqa', route_ranks=ranks)
    path = semantic_root / 'fiqa' / 'opensearch' / 'relevance-trace.jsonl'
    row = json.loads(path.read_text(encoding='utf-8'))
    row['relevant_docs'][0]['grade'] = 2.0
    path.write_text(json.dumps(row) + '\n', encoding='utf-8')

    with pytest.raises(ValueError, match='relevance mismatch'):
        evaluate_dataset(
            'fiqa',
            semantic_root=semantic_root,
            bm25_root=bm25_root,
            bm25_storage_bytes=None,
        )


def test_empty_ranking_is_valid(tmp_path: Path) -> None:
    path = tmp_path / 'rankings.jsonl'
    write_jsonl(path, [{'query_id': 'q1', 'doc_ids': [], 'scores': []}])

    assert load_ranking_positions(path) == {'q1': {}}
