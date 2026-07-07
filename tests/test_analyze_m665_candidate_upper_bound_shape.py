import argparse
import json
import sys
from pathlib import Path

import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.analyze_m665_candidate_upper_bound_shape import (
    paired_delta_summary,
)
from scripts.analyze_m665_candidate_upper_bound_shape import run
from scripts.analyze_m665_candidate_upper_bound_shape import signal_classification


def test_signal_classifies_selected_ranking_signal() -> None:
    output = signal_classification(
        epsilon=1.0e-12,
        selected_trained_checkpoint=True,
        trace_deltas={
            'candidate_upper_bound': 0.0,
            'dense_overlap_at_100': -0.0001,
            'map_at_100': 0.0001,
            'recall_at_100': 0.0002,
        },
    )

    assert output == 'selected_ranking_signal_cub_flat'


def test_signal_classifies_rejected_candidate_shape_signal() -> None:
    output = signal_classification(
        epsilon=1.0e-12,
        selected_trained_checkpoint=False,
        trace_deltas={
            'candidate_upper_bound': 0.0005,
            'dense_overlap_at_100': -0.002,
            'map_at_100': -0.0003,
            'recall_at_100': 0.0001,
        },
    )

    assert output == 'rejected_candidate_shape_signal'


def test_paired_delta_summary_counts_recall_gain_without_cub() -> None:
    rows = [
        {
            'candidate_upper_bound': 0.7,
            'dense_overlap_at_100': 0.9,
            'map_at_100': 0.3,
            'mrr_at_20': 0.4,
            'ndcg_at_10': 0.5,
            'query_id': 'q1',
            'recall_at_100': 0.5,
            'source': 'base',
            'split': 'test',
        },
        {
            'candidate_upper_bound': 0.7,
            'dense_overlap_at_100': 0.89,
            'map_at_100': 0.31,
            'mrr_at_20': 0.4,
            'ndcg_at_10': 0.5,
            'query_id': 'q1',
            'recall_at_100': 0.6,
            'source': 'candidate',
            'split': 'test',
        },
        {
            'candidate_upper_bound': 0.72,
            'dense_overlap_at_100': 1.0,
            'map_at_100': 0.32,
            'mrr_at_20': 0.4,
            'ndcg_at_10': 0.5,
            'query_id': 'q1',
            'recall_at_100': 0.6,
            'source': 'dense',
            'split': 'test',
        },
    ]

    output = paired_delta_summary(
        baseline_source='base',
        candidate_source='candidate',
        dense_source='dense',
        epsilon=1.0e-12,
        rows=rows,
    )

    assert output['test']['matched_queries'] == 1
    assert output['test']['category_counts'] == {
        'dense_overlap_loss': 1,
        'recall_gain': 1,
        'recall_gain_without_cub_gain': 1,
    }
    assert (
        output['test']['candidate_vs_baseline_delta']['recall_at_100']
        == pytest.approx(0.1)
    )


def test_run_writes_json_and_report(tmp_path: Path) -> None:
    run_json = tmp_path / 'run.json'
    rows_jsonl = tmp_path / 'rows.jsonl'
    run_json.write_text(json.dumps({
        'decision': {
            'deltas': {'recall_at_100': 0.1},
            'failed_checks': [],
            'selected_epoch': 1,
            'status': 'smoke_gate_passed',
        },
        'trace': [{
            'epoch': 1,
            'gate': {
                'deltas': {
                    'candidate_upper_bound': 0.0,
                    'dense_overlap_at_100': 0.0,
                    'map_at_100': 0.01,
                    'recall_at_100': 0.1,
                },
                'failed_checks': [],
                'status': 'smoke_gate_passed',
            },
            'global_step': 10,
            'losses': {'loss': 1.0},
        }],
        'training': {
            'best_epoch': 1,
            'best_global_step': 10,
            'selected_trained_checkpoint': True,
        },
    }))
    rows = [
        {
            'candidate_upper_bound': 1.0,
            'dense_overlap_at_100': 1.0,
            'map_at_100': 0.1,
            'mrr_at_20': 0.2,
            'ndcg_at_10': 0.3,
            'query_id': 'q1',
            'recall_at_100': 0.4,
            'source': 'base',
            'split': 'test',
        },
        {
            'candidate_upper_bound': 1.0,
            'dense_overlap_at_100': 1.0,
            'map_at_100': 0.2,
            'mrr_at_20': 0.2,
            'ndcg_at_10': 0.3,
            'query_id': 'q1',
            'recall_at_100': 0.5,
            'source': 'candidate',
            'split': 'test',
        },
    ]
    rows_jsonl.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    args = argparse.Namespace(
        baseline_source='base',
        candidate_source='candidate',
        dense_source='dense',
        epsilon=1.0e-12,
        output_root=tmp_path / 'out',
        report_root=tmp_path,
        run=[f'TOY={run_json}:{rows_jsonl}'],
        run_name='toy_m665',
    )

    output = run(args)

    assert Path(output['artifacts']['json']).exists()
    assert Path(output['artifacts']['report']).exists()
    assert output['runs']['TOY']['signal_classification'] == (
        'selected_ranking_signal_cub_flat'
    )
