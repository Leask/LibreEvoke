import argparse
import json
from pathlib import Path

from scripts.compile_m603_native_surface_matrix import compile_surface


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + '\n', encoding='utf-8')


def summary(
    *,
    ndcg: float,
    recall: float,
    mrr: float,
    overlap: float | None = None,
) -> dict:
    return {
        'candidate_upper_bound': recall + 0.1,
        'dense_overlap_at_100': overlap,
        'map_at_100': ndcg - 0.1,
        'mrr_at_20': mrr,
        'ndcg_at_10': ndcg,
        'query_count': 2,
        'recall_at_100': recall,
    }


def query_rows(*query_ids: str) -> list[dict]:
    return [
        {
            'metrics': {'recall_at_100': 1.0},
            'query_id': query_id,
        }
        for query_id in query_ids
    ]


def test_compile_surface_combines_baselines_and_native_rows(
    tmp_path: Path,
) -> None:
    baseline_root = tmp_path / 'baselines'
    eval_root = tmp_path / 'evals'
    dataset = 'nfcorpus'
    surface = 'smoke'

    write_json(
        baseline_root / dataset / 'baselines.json',
        {
            'rows': [
                {'source': 'bm25', 'summary': summary(
                    ndcg=0.2,
                    recall=0.3,
                    mrr=0.4,
                ), 'query_rows': query_rows('q1', 'q2')},
                {'source': 'dense', 'summary': summary(
                    ndcg=0.5,
                    recall=0.6,
                    mrr=0.7,
                ), 'query_rows': query_rows('q1', 'q2')},
            ],
        },
    )
    for source, values in {
        'M549U': (0.3, 0.4, 0.5, 0.6),
        'P1-a010': (0.6, 0.7, 0.8, 0.9),
        'P1-a0125': (0.7, 0.8, 0.9, 0.95),
    }.items():
        ndcg, recall, mrr, overlap = values
        write_json(
            eval_root / surface / dataset / source / 'eval.json',
            {
                'query_rows': query_rows('q1', 'q2'),
                'summary': summary(
                    ndcg=ndcg,
                    recall=recall,
                    mrr=mrr,
                    overlap=overlap,
                ),
            },
        )

    payload = compile_surface(argparse.Namespace(
        baseline_root=baseline_root,
        clean_heldout_datasets='',
        datasets=dataset,
        default_split='seen_regression',
        eval_root=eval_root,
        seen_datasets=dataset,
        sources='M549U,P1-a010,P1-a0125',
        surface=surface,
    ))

    assert set(payload['macro']) == {
        'BM25',
        'M549U',
        'P1-a010',
        'P1-a0125',
        'dense',
    }
    assert payload['macro']['P1-a0125']['ndcg_at_10'] == 0.7
    assert payload['macro']['P1-a0125']['recall_at_100'] == 0.8
    assert payload['macro']['P1-a0125']['mrr_at_20'] == 0.9
    assert payload['macro']['P1-a0125']['dense_overlap_at_100'] == 0.95
    assert payload['recommendation'] == (
        'promote P1-a0125 as fixed candidate on this surface.'
    )
    assert payload['clean_recommendation'] == (
        'do not make a clean promotion claim: no clean-heldout native rows '
        'are present in this matrix.'
    )
    assert payload['macro_by_split']['seen_regression']['P1-a0125'][
        'ndcg_at_10'
    ] == 0.7
    assert payload['macro_by_split']['clean_heldout'] == {}
    assert payload['rows'][0]['split'] == 'seen_regression'
    assert payload['query_count_consistency']['consistent'] is True
    assert payload['query_identity_consistency']['consistent'] is True


def test_compile_surface_tracks_clean_heldout_split(tmp_path: Path) -> None:
    baseline_root = tmp_path / 'baselines'
    eval_root = tmp_path / 'evals'
    surface = 'smoke'

    for dataset, base_ndcg in {
        'seen_ds': 0.2,
        'heldout_ds': 0.4,
    }.items():
        write_json(
            baseline_root / dataset / 'baselines.json',
            {
                'rows': [
                    {'source': 'bm25', 'summary': summary(
                        ndcg=base_ndcg,
                        recall=0.3,
                        mrr=0.4,
                    ), 'query_rows': query_rows('q1', 'q2')},
                ],
            },
        )
        for source, ndcg in {
            'M549U': base_ndcg + 0.1,
            'P1-a010': base_ndcg + 0.2,
            'P1-a0125': base_ndcg + 0.3,
        }.items():
            write_json(
                eval_root / surface / dataset / source / 'eval.json',
                {
                    'query_rows': query_rows('q1', 'q2'),
                    'summary': summary(
                        ndcg=ndcg,
                        recall=0.7,
                        mrr=0.8,
                        overlap=0.9,
                    ),
                },
            )

    payload = compile_surface(argparse.Namespace(
        baseline_root=baseline_root,
        clean_heldout_datasets='heldout_ds',
        datasets='seen_ds,heldout_ds',
        default_split='unknown',
        eval_root=eval_root,
        seen_datasets='seen_ds',
        sources='M549U,P1-a010,P1-a0125',
        surface=surface,
    ))

    assert payload['macro_by_split']['seen_regression']['P1-a0125'][
        'dataset_count'
    ] == 1
    assert payload['macro_by_split']['clean_heldout']['P1-a0125'][
        'dataset_count'
    ] == 1
    assert payload['macro_by_split']['clean_heldout']['P1-a0125'][
        'ndcg_at_10'
    ] == 0.7
    assert payload['clean_recommendation'] == (
        'promote P1-a0125 as fixed candidate on this surface.'
    )


def test_compile_surface_flags_query_count_mismatch(tmp_path: Path) -> None:
    baseline_root = tmp_path / 'baselines'
    eval_root = tmp_path / 'evals'
    dataset = 'nfcorpus'
    surface = 'smoke'

    write_json(
        baseline_root / dataset / 'baselines.json',
        {
            'rows': [
                {'source': 'bm25', 'summary': summary(
                    ndcg=0.2,
                    recall=0.3,
                    mrr=0.4,
                )},
            ],
        },
    )
    write_json(
        eval_root / surface / dataset / 'P1-a0125' / 'eval.json',
        {'summary': {
            **summary(ndcg=0.3, recall=0.4, mrr=0.5),
            'query_count': 1,
        }},
    )

    payload = compile_surface(argparse.Namespace(
        baseline_root=baseline_root,
        clean_heldout_datasets='',
        datasets=dataset,
        default_split='seen_regression',
        eval_root=eval_root,
        seen_datasets=dataset,
        sources='P1-a0125',
        surface=surface,
    ))

    assert payload['query_count_consistency']['consistent'] is False
    assert payload['query_count_consistency']['query_counts'] == {
        'BM25': 2,
        'P1-a0125': 1,
    }


def test_compile_surface_flags_query_identity_mismatch(
    tmp_path: Path,
) -> None:
    baseline_root = tmp_path / 'baselines'
    eval_root = tmp_path / 'evals'
    dataset = 'nfcorpus'
    surface = 'smoke'

    write_json(
        baseline_root / dataset / 'baselines.json',
        {
            'rows': [
                {
                    'query_rows': query_rows('q1', 'q2'),
                    'source': 'bm25',
                    'summary': summary(ndcg=0.2, recall=0.3, mrr=0.4),
                },
            ],
        },
    )
    write_json(
        eval_root / surface / dataset / 'P1-a0125' / 'eval.json',
        {
            'query_rows': query_rows('q1', 'q3'),
            'summary': summary(ndcg=0.3, recall=0.4, mrr=0.5),
        },
    )

    payload = compile_surface(argparse.Namespace(
        baseline_root=baseline_root,
        clean_heldout_datasets='',
        datasets=dataset,
        default_split='seen_regression',
        eval_root=eval_root,
        seen_datasets=dataset,
        sources='P1-a0125',
        surface=surface,
    ))

    identity = payload['query_identity_consistency']
    assert identity['consistent'] is False
    assert identity['checked'] is True
    assert identity['mismatched'][0]['dataset'] == dataset
