from scripts.export_m666_per_positive_rank_audit import positive_class
from scripts.export_m666_per_positive_rank_audit import summarize_rows


def test_positive_class_promoted_to_top100() -> None:
    output = positive_class(
        baseline_rank=140,
        candidate_rank=80,
        eval_top_k=1000,
        top_k=100,
    )

    assert output == 'promoted_to_top100'


def test_positive_class_candidate_upper_bound_gain() -> None:
    output = positive_class(
        baseline_rank=1400,
        candidate_rank=800,
        eval_top_k=1000,
        top_k=100,
    )

    assert output == 'candidate_upper_bound_gain'


def test_positive_class_present_below_top100() -> None:
    output = positive_class(
        baseline_rank=120,
        candidate_rank=130,
        eval_top_k=1000,
        top_k=100,
    )

    assert output == 'present_below_top100'


def test_summarize_rows_counts_top100_and_cub_deltas() -> None:
    rows = [
        {
            'baseline_rank': 140,
            'candidate_rank': 80,
            'class': 'promoted_to_top100',
        },
        {
            'baseline_rank': 40,
            'candidate_rank': 120,
            'class': 'displaced_from_top100',
        },
        {
            'baseline_rank': 1500,
            'candidate_rank': 900,
            'class': 'candidate_upper_bound_gain',
        },
    ]

    output = summarize_rows(rows)

    assert output['class_counts'] == {
        'candidate_upper_bound_gain': 1,
        'displaced_from_top100': 1,
        'promoted_to_top100': 1,
    }
    assert output['cub_hit_delta_count'] == 1
    assert output['positive_count'] == 3
    assert output['top100_hit_delta_count'] == 0
