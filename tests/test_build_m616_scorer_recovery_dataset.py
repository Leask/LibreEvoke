from scripts.build_m616_scorer_recovery_dataset import category_for_row
from scripts.build_m616_scorer_recovery_dataset import output_row
from scripts.build_m616_scorer_recovery_dataset import selected_for_recovery
from scripts.build_m616_scorer_recovery_dataset import selected_tail_negative
from scripts.build_m616_scorer_recovery_dataset import stable_split
from scripts.build_m616_scorer_recovery_dataset import summarize_categories


def test_category_marks_under_ranked_dense_miss_positive() -> None:
    row = {
        'label': 1,
        'candidate_present': True,
        'fused_rank': 180,
    }

    category = category_for_row(row, dense_rank=None, top_k=100)

    assert category == 'under_ranked_dense_miss_positive'
    assert selected_for_recovery(category)


def test_category_excludes_candidate_miss_from_training_selection() -> None:
    row = {
        'label': 1,
        'candidate_present': False,
        'fused_rank': None,
    }

    category = category_for_row(row, dense_rank=None, top_k=100)

    assert category == 'candidate_miss_positive'
    assert not selected_for_recovery(category)


def test_output_row_sets_recovery_target_flags() -> None:
    row = {
        'dataset': 'toy',
        'query_id': 'q1',
        'doc_id': 'd1',
        'label': 1,
        'candidate_present': True,
        'fused_rank': 101,
        'p1_rank': 120,
        'bm25_rank': 9,
        'p1_score': 0.2,
        'bm25_score': 4.0,
        'fused_score': 1.0,
        'p1_zscore': -0.5,
        'bm25_zscore': 2.0,
        'fused_zscore': 1.5,
    }

    out = output_row(
        row,
        category='under_ranked_dense_miss_positive',
        dense_rank=None,
        split='train',
        top_k=100,
    )

    assert out['label'] == 1
    assert out['recovery_target']
    assert out['dense_miss_recovery_target']
    assert out['bm25_rank'] == 9
    assert out['dense_hit_at_k'] is False


def test_stable_split_is_dataset_aware_and_stable() -> None:
    first = stable_split(
        dataset='toy',
        query_id='q1',
        split_salt='salt',
        train_fraction=0.8,
    )
    second = stable_split(
        dataset='toy',
        query_id='q1',
        split_salt='salt',
        train_fraction=0.8,
    )
    other_dataset = stable_split(
        dataset='other',
        query_id='q1',
        split_salt='salt',
        train_fraction=0.8,
    )

    assert first == second
    assert first in {'train', 'eval'}
    assert other_dataset in {'train', 'eval'}


def test_summarize_reports_under_ranked_dense_miss_share() -> None:
    summary = summarize_categories(
        {
            'rows_scanned': 10,
            'rows_selected': 5,
            'positive_rows': 4,
            'under_ranked_dense_hit_positive': 1,
            'under_ranked_dense_miss_positive': 3,
        },
    )

    assert summary['selected_rate'] == 0.5
    assert summary['under_ranked_dense_miss_share'] == 0.75


def test_tail_negative_sampling_obeys_stride_and_budget() -> None:
    row = {
        'fused_rank': 111,
    }

    assert selected_tail_negative(
        row,
        category='tail_negative_dense_miss',
        current_count=0,
        max_tail_negatives_per_query=2,
        tail_negative_stride=10,
        top_k=100,
    )
    assert not selected_tail_negative(
        row,
        category='tail_negative_dense_miss',
        current_count=2,
        max_tail_negatives_per_query=2,
        tail_negative_stride=10,
        top_k=100,
    )
    assert not selected_tail_negative(
        {'fused_rank': 112},
        category='tail_negative_dense_miss',
        current_count=0,
        max_tail_negatives_per_query=2,
        tail_negative_stride=10,
        top_k=100,
    )
