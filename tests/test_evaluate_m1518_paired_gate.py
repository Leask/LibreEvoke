from __future__ import annotations

import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from evaluate_m1518_paired_gate import apply_gate  # noqa: E402


def evaluation(
    step: int,
    *,
    top_df: float,
    touch: float,
    pair_accuracy: float,
) -> dict:
    return {
        'kind': 'evaluation',
        'optimizer_step': step,
        'kl': 0.5,
        'pair_accuracy': pair_accuracy,
        'top_atom_df_ratio': top_df,
        'head_1pct_posting_share': 0.4,
        'touched_document_ratio_mean': touch,
    }


def test_gate_authorizes_only_conjunctive_improvement() -> None:
    initial = evaluation(0, top_df=1.0, touch=1.0, pair_accuracy=0.70)
    prefix = evaluation(100, top_df=0.95, touch=0.9, pair_accuracy=0.71)
    flops = [
        initial,
        prefix,
        evaluation(400, top_df=0.9, touch=0.8, pair_accuracy=0.72),
    ]
    df_flops = [
        dict(initial),
        dict(prefix),
        evaluation(400, top_df=0.7, touch=0.6, pair_accuracy=0.71),
    ]

    payload = apply_gate(flops, df_flops, pair_accuracy_tolerance=0.02)

    assert payload['decision'] == 'authorize_m1518_s2'
    assert all(payload['checks'].values())


def test_gate_stops_touch_only_improvement_with_ranking_damage() -> None:
    initial = evaluation(0, top_df=1.0, touch=1.0, pair_accuracy=0.70)
    prefix = evaluation(100, top_df=0.95, touch=0.9, pair_accuracy=0.71)
    flops = [
        initial,
        prefix,
        evaluation(400, top_df=0.9, touch=0.8, pair_accuracy=0.72),
    ]
    df_flops = [
        dict(initial),
        dict(prefix),
        evaluation(400, top_df=0.7, touch=0.6, pair_accuracy=0.65),
    ]

    payload = apply_gate(flops, df_flops, pair_accuracy_tolerance=0.02)

    assert payload['decision'] == 'stop_m1518_s1'
    assert not payload['checks']['pair_accuracy_within_paired_tolerance']


def test_gate_stops_when_pre_df_refresh_checkpoint_diverges() -> None:
    initial = evaluation(0, top_df=1.0, touch=1.0, pair_accuracy=0.70)
    prefix = evaluation(100, top_df=0.95, touch=0.9, pair_accuracy=0.71)
    divergent_prefix = dict(prefix)
    divergent_prefix['kl'] = 0.6
    flops = [
        initial,
        prefix,
        evaluation(400, top_df=0.9, touch=0.8, pair_accuracy=0.72),
    ]
    df_flops = [
        dict(initial),
        divergent_prefix,
        evaluation(400, top_df=0.7, touch=0.6, pair_accuracy=0.71),
    ]

    payload = apply_gate(flops, df_flops, pair_accuracy_tolerance=0.02)

    assert payload['decision'] == 'stop_m1518_s1'
    assert not payload['checks']['pre_df_refresh_parity']
