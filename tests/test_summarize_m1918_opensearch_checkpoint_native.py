from argparse import Namespace
import json
from pathlib import Path

from scripts.summarize_m1918_opensearch_checkpoint_native import run


METRICS = (
    'ndcg_at_10',
    'map_at_100',
    'recall_at_100',
    'mrr_at_20',
    'dense_overlap_at_100',
    'candidate_upper_bound',
)


def write_result(
    path: Path,
    *,
    values: dict[str, float],
    latency: float = 10.0,
    storage: int = 100,
) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({
            'query_set': ['q1'],
            'summary': {
                'query_count': 1,
                **values,
            },
            'query_rows': [{'query_latency_ms': latency}],
            'native_storage': {'total_bytes': storage},
        }),
        encoding='utf-8',
    )


def arguments(tmp_path: Path) -> Namespace:
    return Namespace(
        baseline_root=tmp_path / 'baseline',
        candidate_root=tmp_path / 'candidate',
        datasets='fiqa',
        output_json=tmp_path / 'unused.json',
        output_md=tmp_path / 'unused.md',
    )


def test_run_authorizes_strictly_positive_bounded_candidate(
    tmp_path: Path,
) -> None:
    baseline = {metric: 0.5 for metric in METRICS}
    candidate = {metric: 0.51 for metric in METRICS}
    write_result(
        tmp_path / 'baseline/fiqa/opensearch/summary.json',
        values=baseline,
    )
    write_result(
        tmp_path / 'candidate/fiqa/opensearch_m1918/summary.json',
        values=candidate,
        latency=11.0,
        storage=101,
    )

    payload = run(arguments(tmp_path))

    assert payload['pass'] is True
    assert payload['decision'] == (
        'authorize_broader_opensearch_parent_continuation'
    )


def test_run_rejects_single_head_metric_row_harm(tmp_path: Path) -> None:
    baseline = {metric: 0.5 for metric in METRICS}
    candidate = {metric: 0.51 for metric in METRICS}
    candidate['ndcg_at_10'] = 0.47
    write_result(
        tmp_path / 'baseline/fiqa/opensearch/summary.json',
        values=baseline,
    )
    write_result(
        tmp_path / 'candidate/fiqa/opensearch_m1918/summary.json',
        values=candidate,
    )

    payload = run(arguments(tmp_path))

    assert payload['rows'][0]['row_safe'] is False
    assert payload['pass'] is False
    assert payload['decision'] == 'reject_native_opensearch_parent_promotion'
