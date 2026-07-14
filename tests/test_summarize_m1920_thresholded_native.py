import argparse
import json
from pathlib import Path

from scripts import summarize_m1920_thresholded_native as module


def write_result(path: Path, value: float, latency: float, storage: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            'summary': {
                'ndcg_at_10': value,
                'map_at_100': value,
                'recall_at_100': value,
                'mrr_at_20': value,
                'dense_overlap_at_100': value,
                'candidate_upper_bound': value,
                'query_count': 1,
            },
            'query_rows': [{'query_latency_ms': latency}],
            'query_set': {'sha256': 'same'},
            'native_storage': {'total_bytes': storage},
        }),
        encoding='utf-8',
    )


def test_run_promotes_only_full_native_gain(tmp_path: Path) -> None:
    baseline = tmp_path / 'baseline'
    raw = tmp_path / 'raw'
    candidate = tmp_path / 'candidate'
    write_result(baseline / 'fiqa/opensearch/summary.json', 0.5, 10.0, 100)
    write_result(raw / 'fiqa/opensearch_m1918/summary.json', 0.49, 15.0, 105)
    write_result(
        candidate / 'fiqa/opensearch_m1920_t005/summary.json',
        0.51,
        11.0,
        102,
    )
    args = argparse.Namespace(
        baseline_root=baseline,
        raw_root=raw,
        candidate_root=candidate,
        datasets='fiqa',
        threshold=0.05,
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
    )

    payload = module.run(args)

    assert payload['pass'] is True
    assert payload['decision'] == 'promote_thresholded_opensearch_checkpoint'
    assert payload['cost_ratios']['storage'] == 1.02
    assert 'Global qrels-free impact floor' in module.render(payload)
