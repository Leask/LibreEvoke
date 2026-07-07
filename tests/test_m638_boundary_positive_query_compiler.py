import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scripts.train_m638_boundary_positive_query_compiler import (
    build_boundary_cases,
)
from scripts.train_m638_boundary_positive_query_compiler import combined_gate


def test_build_boundary_cases_finds_positive_outside_top_boundary() -> None:
    task = SimpleNamespace(
        doc_ids=['d0', 'd1', 'd2', 'd3'],
        doc_m549=np.eye(4, dtype=np.float32),
        doc_root=np.eye(4, dtype=np.float32),
        qrels={'q0': {'d2': 1.0}},
        query_ids=['q0'],
        query_m549=np.asarray([[4.0, 3.0, 2.0, 1.0]], dtype=np.float32),
        query_root=np.asarray([[4.0, 3.0, 2.0, 1.0]], dtype=np.float32),
        splits={'dev': [], 'test': [], 'train': [0]},
        task='toy',
    )
    args = argparse.Namespace(
        boundary_top_k=2,
        candidate_k=3,
        eval_top_k=4,
        max_dev_queries_per_task=8,
        max_test_queries_per_task=8,
        max_train_queries_per_task=8,
        seed=1,
    )

    all_cases, boundary_cases, audit = build_boundary_cases([task], args=args)

    assert len(all_cases['train']) == 1
    assert len(boundary_cases['train']) == 1
    assert audit['splits']['train']['boundary_positive_count'] == 1
    assert audit['splits']['train']['query_with_boundary_positive'] == 1


def test_combined_gate_requires_boundary_recall() -> None:
    passing_child = {
        'checks': {
            'dense_overlap_guard': True,
            'map_non_negative': True,
            'mrr_guard': True,
            'ndcg_guard': True,
            'recall_positive': True,
            'trained_checkpoint_selected': True,
        },
        'status': 'smoke_gate_passed',
    }
    failing_boundary = {
        'checks': {
            **passing_child['checks'],
            'recall_positive': False,
        },
        'status': 'smoke_gate_failed',
    }

    failed = combined_gate(
        all_gate=passing_child,
        boundary_gate=failing_boundary,
    )
    passed = combined_gate(
        all_gate=passing_child,
        boundary_gate=passing_child,
    )

    assert failed['status'] == 'smoke_gate_failed'
    assert 'boundary_recall_positive' in failed['failed_checks']
    assert passed['status'] == 'smoke_gate_passed'
