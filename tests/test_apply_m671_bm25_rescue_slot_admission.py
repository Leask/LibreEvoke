import argparse
import json

from scripts.apply_m671_bm25_rescue_slot_admission import run


def test_m671_writes_eval_style_outputs(tmp_path) -> None:
    rows_path = tmp_path / 'rows.jsonl'
    rows = [{
        'bm25_rank': 150,
        'bm25_score': 0.1,
        'candidate_present': True,
        'dataset': 'toy',
        'doc_id': 'head',
        'fused_rank': 1,
        'label': 0,
        'query_id': 'q1',
        'rel_score': 0.0,
    }]
    for rank in range(2, 102):
        rows.append({
            'bm25_rank': 200 + rank,
            'bm25_score': 1.0 / rank,
            'candidate_present': True,
            'dataset': 'toy',
            'doc_id': f'negative_{rank}',
            'fused_rank': rank,
            'label': 0,
            'query_id': 'q1',
            'rel_score': 0.0,
        })
    rows.append({
        'bm25_rank': 1,
        'bm25_score': 10.0,
        'candidate_present': True,
        'dataset': 'toy',
        'doc_id': 'positive',
        'fused_rank': 102,
        'label': 1,
        'query_id': 'q1',
        'rel_score': 1.0,
    })
    rows_path.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )

    payload = run(argparse.Namespace(
        admission_feature='bm25_score',
        baseline_source_label='P1-fixed',
        eval_root=tmp_path / 'evals',
        input_jsonl=[rows_path],
        output_json=tmp_path / 'out.json',
        output_md=tmp_path / 'out.md',
        output_root=tmp_path,
        preserve_top_k=1,
        source_label='P1+M671',
        surface='smoke',
    ))

    assert payload['guard']['status'] == 'accepted'
    assert payload['baseline']['macro']['recall_at_100'] == 0.0
    assert payload['candidate']['macro']['recall_at_100'] == 1.0

    eval_path = tmp_path / 'evals/smoke/toy/P1+M671/eval.json'
    baseline_path = tmp_path / 'evals/smoke/toy/P1-fixed/eval.json'
    eval_payload = json.loads(eval_path.read_text(encoding='utf-8'))
    baseline_payload = json.loads(baseline_path.read_text(encoding='utf-8'))

    assert eval_payload['schema'] == 'm671_eval_style_summary_v1'
    assert eval_payload['summary']['query_count'] == 1
    assert eval_payload['query_set']['query_count'] == 1
    assert 'query_ids_sha256' in eval_payload['query_set']
    assert (
        eval_payload['summary']['query_ids_sha256']
        == eval_payload['query_set']['query_ids_sha256']
    )
    assert eval_payload['summary']['recall_at_100'] == 1.0
    assert baseline_payload['summary']['recall_at_100'] == 0.0
