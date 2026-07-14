import argparse
import json

from scripts.probe_m634_compiler_basis_repair import load_rows_fast
from scripts.probe_m634_compiler_basis_repair import ranked_rows
from scripts.probe_m634_compiler_basis_repair import repaired_scores
from scripts.probe_m634_compiler_basis_repair import run


def synthetic_row(
    *,
    dense_rank,
    doc_id,
    label,
    p1_rank,
    query_id='q1',
    split='eval',
) -> dict:
    is_tail = doc_id.endswith('tail')
    return {
        'atom_conflict_rate': 1.0 if is_tail else 0.0,
        'atom_negative_mass': 0.0 if is_tail else 1.0,
        'atom_positive_mass': 0.0 if is_tail else 8.0,
        'atom_signed_dot': 0.0 if is_tail else 8.0,
        'atom_weighted_overlap': 0.0 if is_tail else 8.0,
        'candidate_present': True,
        'dataset': 'toy',
        'dense_rank': dense_rank,
        'dense_target_raw': 1.0 if dense_rank is not None else 0.0,
        'doc_id': doc_id,
        'label': label,
        'p1_rank': p1_rank,
        'p1_score': 0.0 if is_tail else 8.0,
        'p1_zscore': 0.0 if is_tail else 8.0,
        'qrel_count_total': 1.0,
        'qrel_ideal_dcg_10': 1.0,
        'query_id': query_id,
        'rel_score': 1.0 if label else 0.0,
        'split': split,
    }


def test_repaired_scores_preserve_top_k(tmp_path) -> None:
    path = tmp_path / 'rows.jsonl'
    rows = [
        synthetic_row(dense_rank=None, doc_id=f'd{index}', label=0, p1_rank=index)
        for index in range(1, 25)
    ]
    rows.append(synthetic_row(
        dense_rank=1,
        doc_id='d_tail',
        label=1,
        p1_rank=120,
    ))
    path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    loaded = load_rows_fast(path)
    scores = repaired_scores(
        loaded,
        family='margin_artifact',
        preserve_top_k=20,
        shift_cap=10.0,
        strength=10.0,
        threshold=-10.0,
    )
    ranked = ranked_rows(loaded, scores, preserve_top_k=20)

    assert [row['doc_id'] for row in ranked[:20]] == [
        f'd{index}' for index in range(1, 21)
    ]


def test_run_writes_m634_outputs(tmp_path) -> None:
    input_path = tmp_path / 'rows.jsonl'
    rows = []
    for split, query_ids in (('train', ('q0',)), ('eval', ('q1',))):
        for query_id in query_ids:
            rows.append(synthetic_row(
                dense_rank=1,
                doc_id=f'{query_id}_tail',
                label=1,
                p1_rank=120,
                query_id=query_id,
                split=split,
            ))
            for index in range(1, 120):
                rows.append(synthetic_row(
                    dense_rank=None,
                    doc_id=f'{query_id}_head_{index}',
                    label=0,
                    p1_rank=index,
                    query_id=query_id,
                    split=split,
                ))
    input_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        dense_kl_regression_tolerance=10.0,
        dense_overlap_tolerance=0.0,
        input_jsonl=input_path,
        min_positive_datasets=1,
        mrr_regression_tolerance=1.0,
        ndcg_regression_tolerance=1.0,
        output_root=tmp_path / 'out',
        preserve_top_k=20,
        report_root=tmp_path,
        shift_cap_grid='10.0',
        split='eval',
        strength_grid='10.0',
        surface='toy_surface',
        threshold_grid='-10.0',
    ))

    assert payload['decision']['status'] == 'smoke_gate_passed'
    assert (tmp_path / 'out/m634_artifact_audit.json').exists()
    assert (tmp_path / 'out/m634_compiler_basis_repair_config.json').exists()
    assert (tmp_path / 'docs/research-reports/m0600-m0699/ii42-m634-p1p8-artifact-audit-report.md').exists()
