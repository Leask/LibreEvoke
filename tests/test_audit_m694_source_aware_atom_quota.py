from collections import Counter

from scripts.audit_m694_source_aware_atom_quota import add_counts
from scripts.audit_m694_source_aware_atom_quota import summarize


def test_add_counts_and_summarize_quota_visibility() -> None:
    counter: Counter[str] = Counter()

    add_counts(
        counter,
        mode='quota',
        target_atoms={1, 2, 3},
        visible_atoms={1, 3, 4},
    )
    add_counts(
        counter,
        mode='quota',
        target_atoms={5},
        visible_atoms={5},
    )

    summary = summarize(counter, 'quota')

    assert summary['rows'] == 2
    assert summary['target_atoms'] == 4
    assert summary['visible_target_atoms'] == 3
    assert summary['any_hit_rows'] == 2
    assert summary['full_hit_rows'] == 1
    assert summary['atom_visibility_share'] == 0.75
