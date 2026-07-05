import pytest

from scripts.load_p1_atom_jsonl_to_pg import normalize_atom_row
from scripts.load_p1_atom_jsonl_to_pg import has_explicit_empty_atoms


def test_normalize_atom_row_accepts_atom_weights_alias() -> None:
    row = normalize_atom_row(
        {
            'atom_ids': [6, 3],
            'atom_weights': [0.25, 0.5],
            'id': 'doc-1',
        },
        id_field='id',
        default_source=1,
    )

    assert row.doc_id == 'doc-1'
    assert row.atom_ids == [6, 3]
    assert row.atom_impacts == [0.25, 0.5]
    assert row.atom_sources == [1, 1]


def test_normalize_atom_row_rejects_duplicate_atoms() -> None:
    with pytest.raises(ValueError, match='duplicate atom ids'):
        normalize_atom_row(
            {
                'atom_ids': [1, 1],
                'atom_impacts': [0.2, 0.3],
                'id': 'doc-1',
            },
            id_field='id',
            default_source=1,
        )


def test_normalize_atom_row_rejects_bad_source() -> None:
    with pytest.raises(ValueError, match='atom source out of range'):
        normalize_atom_row(
            {
                'atom_ids': [1],
                'atom_impacts': [0.2],
                'atom_sources': [300],
                'id': 'doc-1',
            },
            id_field='id',
            default_source=1,
        )


def test_has_explicit_empty_atoms_requires_empty_payload() -> None:
    assert has_explicit_empty_atoms({
        'atom_ids': [],
        'atom_impacts': [],
        'id': 'empty-text-doc',
    })
    assert not has_explicit_empty_atoms({
        'atom_ids': [],
        'id': 'malformed-doc',
    })
    assert not has_explicit_empty_atoms({
        'atom_ids': [1],
        'atom_impacts': [0.2],
        'id': 'normal-doc',
    })
