"""No peer exposure, no missing labels, no duplicated families."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1210_privatepairs import pack, private


def test_private_checks_aliases_not_just_product_ids():
    by = {1: {0, 1, 2, 3, 4, 12}, 2: {0, 1, 5, 6, 7, 13}}
    family = {k: k for k in range(14)}
    family[5] = 2
    pool = private([[1, 2, 0, 1]], by, family, {0, 1, 12})
    assert pool == {1: [3, 4], 2: [6, 7, 13]}


def test_pack_retains_only_two_disjoint_strict_sources_per_query():
    rows = [[1, 2, 0, 1], [3, 4, 10, 11]]
    family = {k: k for k in range(12)}
    pool = {1: [2, 3, 4, 5], 2: [6, 7, 8, 9]}
    pool.update({3: pool[1], 4: pool[2]})
    grade = {(q, d): 'E' if d % 2 else 'I' for q in pool for d in pool[q]}
    report, matched = pack(rows, pool, family, grade)
    assert report == dict(n=2, width=2, strict=2, packed=1)
    assert matched[0][:4] == rows[0]
    reverse = {k: 'E' if y == 'I' else 'I' for k, y in grade.items()}
    assert pack(rows, pool, family, reverse)[1] == matched
    grade[1, 2] = 'E'
    assert pack(rows, pool, family, grade)[1][0][:4] == rows[1]


def test_missing_label_never_becomes_a_negative():
    with pytest.raises(KeyError):
        pack([[1, 2, 0, 1]], {1: range(2, 6), 2: range(6, 10)}, {i: i for i in range(10)}, {})
