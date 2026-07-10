from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch


SCRIPTS = Path(__file__).parents[1] / 'scripts'
SCRIPT = SCRIPTS / 'build_m1520_ursi_codebook.py'
SPEC = importlib.util.spec_from_file_location('m1520_codebook', SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_hash_selection_is_stable_and_not_input_order_dependent(
    tmp_path: Path,
) -> None:
    path_a = tmp_path / 'a.jsonl'
    path_b = tmp_path / 'b.jsonl'
    rows = [
        {'id': f'd{index}', 'text': f'text {index}'} for index in range(10)
    ]
    path_a.write_text(
        ''.join(json.dumps(row) + '\n' for row in rows),
        encoding='utf-8',
    )
    path_b.write_text(
        ''.join(json.dumps(row) + '\n' for row in reversed(rows)),
        encoding='utf-8',
    )

    selected_a = MODULE.select_rows_by_hash(path_a, 4, 1520)
    selected_b = MODULE.select_rows_by_hash(path_b, 4, 1520)

    assert [row.row_id for row in selected_a] == [
        row.row_id for row in selected_b
    ]


def test_empty_document_is_preserved_but_empty_query_is_rejected(
    tmp_path: Path,
) -> None:
    path = tmp_path / 'rows.jsonl'
    path.write_text('{"id":"empty","text":""}\n', encoding='utf-8')

    rows = list(MODULE.iter_text_rows(path, allow_empty=True))

    assert rows == [MODULE.TextRow(row_id='empty', text='')]
    with pytest.raises(ValueError, match='empty text'):
        list(MODULE.iter_text_rows(path))


def test_residualize_removes_background_component() -> None:
    vectors = torch.tensor([[2.0, 1.0], [2.0, -1.0]])
    mean = torch.tensor([1.0, 0.0])
    components = torch.tensor([[1.0], [0.0]])

    normalized, energy = MODULE.residualize(vectors, mean, components)

    assert torch.allclose(normalized[:, 0], torch.zeros(2))
    assert torch.allclose(normalized[:, 1].abs(), torch.ones(2))
    assert torch.all(energy > 0.0)


def test_spherical_kmeans_separates_two_directions() -> None:
    vectors = torch.tensor(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [-1.0, 0.0],
            [-0.99, -0.01],
        ]
    )
    vectors = torch.nn.functional.normalize(vectors, dim=1)

    _centroids, assignments, stats = MODULE.spherical_kmeans(
        vectors,
        2,
        5,
        seed=3,
        chunk_size=2,
    )

    assert assignments[0] == assignments[1]
    assert assignments[2] == assignments[3]
    assert assignments[0] != assignments[2]
    assert stats['empty_clusters'] == 0


def test_spherical_initialization_is_bounded_and_directionally_diverse() -> None:
    vectors = torch.nn.functional.normalize(
        torch.tensor(
            [
                [1.0, 0.0],
                [0.9, 0.1],
                [-1.0, 0.0],
                [-0.9, -0.1],
            ]
        ),
        dim=1,
    )
    generator = torch.Generator().manual_seed(1520)

    centroids = MODULE.initialize_spherical_centroids(
        vectors,
        2,
        generator,
        candidate_limit=4,
    )

    assert float((centroids[0] @ centroids[1]).item()) < -0.9


def test_hierarchical_assignment_produces_stable_concept_ids() -> None:
    vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    coarse = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    fine = torch.tensor(
        [
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
            [0.2, 0.8],
        ]
    )
    fine_offsets = torch.tensor([0, 2, 4])

    concept_ids, similarities = MODULE.assign_hierarchical(
        vectors,
        coarse,
        fine,
        fine_offsets,
    )

    assert concept_ids.tolist() == [0, 2]
    assert torch.allclose(similarities, torch.ones(2))


def test_fine_cluster_allocation_is_proportional_and_bounded() -> None:
    allocation = MODULE.allocate_fine_clusters([2, 4, 8], 10)

    assert allocation == [1, 3, 6]
    assert sum(allocation) == 10
    assert all(
        assigned <= available
        for assigned, available in zip(allocation, [2, 4, 8], strict=True)
    )


def test_document_frequency_loader_counts_unique_keys(tmp_path: Path) -> None:
    path = tmp_path / 'documents.jsonl'
    path.write_text(
        '{"id":"d1","keys":[1,2],"weights":[1,1]}\n'
        '{"id":"d2","keys":[2],"weights":[1]}\n',
        encoding='utf-8',
    )

    counts, documents = MODULE.load_document_frequency(path)

    assert documents == 2
    assert counts == {'1': 1, '2': 2}
