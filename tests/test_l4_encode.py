"""Synthetic checks of score conservation, origin handling and admission."""

import json

import numpy as np
import pytest

import l4_run
from l4_encode import locate, record, winners


@pytest.mark.parametrize('temp,apps,ok', [('30.09', '', True), ('70.0', '', False),
                                          ('30.09', '1024', False)])
def test_idle(monkeypatch, temp, apps, ok):
    replies = iter([f'NVIDIA GeForce RTX 3090, 0, 9, {temp}', apps])
    monkeypatch.setattr(l4_run, 'query', lambda *args: next(replies))
    if ok:
        assert '3090' in l4_run.idle()
    else:
        with pytest.raises(ValueError):
            l4_run.idle()


def test_trace_native_topk_only():
    ids = np.array([[1, 2], [2, 3], [3, 4]])
    vals = np.array([[1., -2], [3, 4], [4, 3]], np.float32)
    gate = np.array([0, -5, 1, 0.75, 1], np.float32)
    pool = np.array([0, 0, 3, 3, 3], np.float32)
    keys, weights, pos = winners(ids, vals, gate, pool, 2)
    assert keys.tolist() == [2, 3]
    assert weights.dtype == np.float16 and weights.tolist() == [3, 3]
    assert pos.tolist() == [1, -2]
    with pytest.raises(ValueError):
        winners(ids, vals, gate, pool + 1, 2)


def test_locate(tmp_path):
    pos = np.array([0, 1, 2, 3, 4, -1, -2])
    offsets = [(0, 4), (5, 9)]
    spans = locate(pos, offsets, False)
    assert (spans[[0, 1, 4, 5, 6]] == -1).all()
    assert spans[2:4].tolist() == [[0, 4], [5, 9]]
    assert (locate(pos, offsets, True) == -1).all()
    record(tmp_path, 'example', [dict(pos=pos, spans=spans)])
    with np.load(tmp_path / 'example.npz') as data:
        assert np.array_equal(data['pos'][0], pos)


def test_unfinished_or_changed(tmp_path, monkeypatch):
    monkeypatch.setattr(l4_run, 'ROOT', tmp_path)
    run = tmp_path / 'runs' / 'example'
    done = run / 'done'
    done.mkdir(parents=True)
    (run / 'src').mkdir()
    (run / 'output.log').touch()
    (run / 'start.json').write_text(json.dumps(dict(gpu=True, seconds=180)))
    assert l4_run.charged(run.parent) == 190
    proof = run / 'exit.json'
    with pytest.raises(ValueError):
        l4_run.verify(run, 'missing')
    l4_run.save(proof, dict(name='example', returncode=0, artifacts={}, source={},
                            log=l4_run.sha(run / 'output.log'), wall=10))
    pin = l4_run.sha(proof)
    assert l4_run.verify(run, pin) == done
    assert l4_run.charged(run.parent) == 10
    (done / 'changed').touch()
    with pytest.raises(ValueError):
        l4_run.verify(run, pin)
