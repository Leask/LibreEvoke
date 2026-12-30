"""Privileged extraction checks."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l145_extract import plan, spans


def test_keeps_original_word_order():
    s = spans('B, A a dog', {'a', 'dog'}, {'b'}, np.random.default_rng(0))
    assert s['own'] == 'a a dog' and s['union'] == 'b a a dog'
    assert len(s['random'].split()) == len(s['own'].split())
    assert s['other'] == 'b'


def test_teacher_controls_assignment():
    v = plan(['blue car', 'red car'], ['red', 'blue'], [1, 0], [[0, 1], [0, 1]], [-1, -1], 1)
    assert v['own'] == [('red', 'blue'), ('', '')]
    assert v['random'][1] == ('', '')
