import argparse
import json

from scripts.check_m605_guarded_matrix import run


def write_matrix(path, rows):
    macro = {}
    for source in {row['source'] for row in rows}:
        source_rows = [row for row in rows if row['source'] == source]
        summary = {
            'candidate_upper_bound': sum(
                row['summary']['candidate_upper_bound']
                for row in source_rows
            ) / len(source_rows),
            'dataset_count': len(source_rows),
            'map_at_100': sum(
                row['summary']['map_at_100']
                for row in source_rows
            ) / len(source_rows),
            'mrr_at_20': sum(
                row['summary']['mrr_at_20']
                for row in source_rows
            ) / len(source_rows),
            'ndcg_at_10': sum(
                row['summary']['ndcg_at_10']
                for row in source_rows
            ) / len(source_rows),
            'query_count': sum(
                row['summary']['query_count']
                for row in source_rows
            ),
            'recall_at_100': sum(
                row['summary']['recall_at_100']
                for row in source_rows
            ) / len(source_rows),
        }
        macro[source] = summary
    path.write_text(
        json.dumps({
            'macro': macro,
            'rows': rows,
        }),
        encoding='utf-8',
    )


def row(dataset, source, *, recall, map_score, ndcg, mrr, cub=0.9):
    return {
        'dataset': dataset,
        'source': source,
        'summary': {
            'candidate_upper_bound': cub,
            'map_at_100': map_score,
            'mrr_at_20': mrr,
            'ndcg_at_10': ndcg,
            'query_count': 1,
            'recall_at_100': recall,
        },
    }


def args(tmp_path, matrix_path):
    return argparse.Namespace(
        allow_guard_harm=False,
        baseline_source='P1-a0125-fixed-union',
        candidate_source='P1-a0125+M605',
        fail_on_reject=False,
        guard_datasets='quora,cqadupstack,webis-touche2020',
        matrix_json=matrix_path,
        max_cub_delta=1.0e-9,
        max_mrr_regression=0.0,
        max_ndcg_regression=0.0,
        min_guard_repairs=2,
        min_map_gain=0.0,
        min_recall_gain=0.0,
        output_json=tmp_path / 'guard.json',
        output_md=tmp_path / 'guard.md',
    )


def test_guarded_matrix_accepts_two_of_three_repairs(tmp_path) -> None:
    matrix_path = tmp_path / 'matrix.json'
    rows = [
        row(
            'quora',
            'P1-a0125-fixed-union',
            recall=0.5,
            map_score=0.5,
            ndcg=0.5,
            mrr=0.5,
        ),
        row(
            'quora',
            'P1-a0125+M605',
            recall=0.6,
            map_score=0.6,
            ndcg=0.6,
            mrr=0.6,
        ),
        row(
            'cqadupstack',
            'P1-a0125-fixed-union',
            recall=0.4,
            map_score=0.4,
            ndcg=0.4,
            mrr=0.4,
        ),
        row(
            'cqadupstack',
            'P1-a0125+M605',
            recall=0.5,
            map_score=0.5,
            ndcg=0.5,
            mrr=0.5,
        ),
        row(
            'webis-touche2020',
            'P1-a0125-fixed-union',
            recall=0.7,
            map_score=0.7,
            ndcg=0.7,
            mrr=0.7,
        ),
        row(
            'webis-touche2020',
            'P1-a0125+M605',
            recall=0.8,
            map_score=0.8,
            ndcg=0.8,
            mrr=0.8,
        ),
    ]
    write_matrix(matrix_path, rows)

    payload = run(args(tmp_path, matrix_path))

    assert payload['accepted'] is True
    assert payload['repaired_guard_count'] == 3


def test_guarded_matrix_rejects_guard_regression(tmp_path) -> None:
    matrix_path = tmp_path / 'matrix.json'
    rows = [
        row(
            'quora',
            'P1-a0125-fixed-union',
            recall=0.5,
            map_score=0.5,
            ndcg=0.5,
            mrr=0.5,
        ),
        row(
            'quora',
            'P1-a0125+M605',
            recall=0.6,
            map_score=0.6,
            ndcg=0.6,
            mrr=0.6,
        ),
        row(
            'cqadupstack',
            'P1-a0125-fixed-union',
            recall=0.6,
            map_score=0.5,
            ndcg=0.5,
            mrr=0.5,
        ),
        row(
            'cqadupstack',
            'P1-a0125+M605',
            recall=0.4,
            map_score=0.6,
            ndcg=0.6,
            mrr=0.6,
        ),
        row(
            'webis-touche2020',
            'P1-a0125-fixed-union',
            recall=0.7,
            map_score=0.7,
            ndcg=0.7,
            mrr=0.7,
        ),
        row(
            'webis-touche2020',
            'P1-a0125+M605',
            recall=0.8,
            map_score=0.8,
            ndcg=0.8,
            mrr=0.8,
        ),
    ]
    write_matrix(matrix_path, rows)

    payload = run(args(tmp_path, matrix_path))

    assert payload['accepted'] is False
    assert payload['guard_results']['cqadupstack']['harmed'] is True
    assert payload['harmed_guard_datasets'] == ['cqadupstack']
    assert payload['status'] == 'rejected_guard_harm'
