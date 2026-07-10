from __future__ import annotations

from collections import Counter

from audit_m1511_splare_head_atoms import (
    DatasetAtoms,
    jaccard,
    lodo_background_atoms,
)


def atoms(dataset: str, counts: dict[int, int]) -> DatasetAtoms:
    return DatasetAtoms(
        dataset=dataset,
        doc_count=100,
        query_count=10,
        doc_df=Counter(counts),
        query_df=Counter(),
    )


def test_jaccard_handles_empty_and_nonempty_sets() -> None:
    assert jaccard(set(), set()) == 1.0
    assert jaccard({1, 2}, {2, 3}) == 1 / 3


def test_lodo_background_uses_only_other_datasets() -> None:
    datasets = {
        'a': atoms('a', {1: 100, 2: 100, 9: 100}),
        'b': atoms('b', {1: 100, 2: 99, 3: 100}),
        'c': atoms('c', {1: 100, 2: 100, 4: 100}),
    }
    assert lodo_background_atoms('a', datasets, 0.99) == {1, 2}
    assert lodo_background_atoms('b', datasets, 0.99) == {1, 2}
