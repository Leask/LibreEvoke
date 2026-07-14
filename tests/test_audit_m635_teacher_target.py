import argparse
import json

import torch

from scripts.audit_m635_teacher_target import run


def write_json(path, payload) -> None:
    path.write_text(json.dumps(payload), encoding='utf-8')


def test_run_writes_teacher_target_audit(tmp_path) -> None:
    m549_json = tmp_path / 'm549.json'
    m549_pt = tmp_path / 'm549.pt'
    m551_json = tmp_path / 'm551.json'
    p1p3_matrix = tmp_path / 'p1p3.json'
    m630_gap = tmp_path / 'm630.json'
    m633_gap = tmp_path / 'm633.json'
    m634_gap = tmp_path / 'm634.json'

    m549_summary = {
        'doc_active_recall': 1.0,
        'doc_support_cosine': 0.99,
        'doc_support_kl': 0.01,
        'query_active_recall': 1.0,
        'query_support_cosine': 0.99,
        'query_support_kl': 0.02,
        'score_pearson_m549': 1.0,
        'top100_overlap_dense': 0.95,
        'top100_overlap_m549': 1.0,
    }
    write_json(m549_json, {'summary': m549_summary})
    torch.save({
        'config': {'compiler_mode': 'active_locked_tail_power'},
        'summary': m549_summary,
        'training': {
            'best_epoch': 1,
            'best_global_step': 10,
            'global_steps': 20,
            'learned_gamma': 1.02,
            'total_parameters': 1,
            'train_rows': 100,
        },
    }, m549_pt)
    write_json(m551_json, {
        'summary': {
            'source_macro': {
                'dense_topk128_sparse': {'recall_at_100': 0.5},
                'm551_shared_locked_support_residual_dream_lite': {
                    'recall_at_100': 0.51,
                },
            },
        },
    })
    write_json(p1p3_matrix, {
        'macro': {
            'P1.3': {'recall_at_100': 0.6},
            'P1.3-a010': {
                'candidate_upper_bound': 0.9,
                'dense_overlap_at_100': 0.8,
                'map_at_100': 0.7,
                'mrr_at_20': 0.6,
                'ndcg_at_10': 0.5,
                'recall_at_100': 0.4,
            },
        },
        'recommendation': 'keep P1.3-a010',
    })
    write_json(m630_gap, {
        'decision': {
            'reason': 'no recall',
            'status': 'stop',
        },
    })
    for path in (m633_gap, m634_gap):
        write_json(path, {
            'best': {
                'delta': {
                    'dense_kl': 0.1,
                    'dense_overlap_at_100': -0.1,
                    'map_at_100': 0.0,
                    'recall_at_100': 0.1,
                },
            },
            'reason': 'guard failed',
            'status': 'stop',
        })

    payload = run(argparse.Namespace(
        m549u_checkpoint=m549_pt,
        m549u_json=m549_json,
        m551_json=m551_json,
        p1p3_matrix=p1p3_matrix,
        m630_gap=m630_gap,
        m633_gap=m633_gap,
        m634_gap=m634_gap,
        output_root=tmp_path / 'out',
        report_root=tmp_path,
    ))

    assert payload['decision']['status'] == 'teacher_target_contract_ready'
    assert payload['target_contract']['primary_target'] == (
        'm549u_active_locked_tail_power'
    )
    assert (tmp_path / 'out/m635_teacher_target_audit.json').exists()
    assert (
        tmp_path / 'docs/research-reports/m0600-m0699/ii42-m635-p1p9-teacher-target-audit-report.md'
    ).exists()
