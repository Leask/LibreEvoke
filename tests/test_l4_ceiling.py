import numpy as np
import pytest

import l4_ceiling

from l4_ceiling import bound


def test_cap_is_not_recall():
    m = np.array([1, 2, 20])
    scores = np.array([[0, 0], [.5, .5], [.5, .5]])
    caps = bound(m, scores)
    assert caps[0].tolist() == [0, 1, 0, 1]
    assert .5 < caps[1, 0] < 1 and caps[2, 0] == 1
    assert np.allclose(caps[:, 1] + caps[:, 2], 1 - scores[:, 0])
    for row in ([.8, .5], [.2, .125]):
        with pytest.raises(ValueError):
            bound(np.array([2]), np.array([row]))


def test_entrypoint_counts_fit_only(tmp_path, monkeypatch):
    rows = [dict(positive=[0], dev=False)] * 137 + [dict(positive=[], dev=True)]
    monkeypatch.setattr(l4_ceiling, 'data', lambda: ([], rows))
    monkeypatch.setattr(l4_ceiling, 'verify', lambda *args: tmp_path)
    methods = ['F', 'dense'] + ['E' + str(s) for s in l4_ceiling.SEEDS]
    np.savez(tmp_path / 'metrics.npz', **{k: np.ones((137, 3)) for k in methods})
    l4_ceiling.main(tmp_path, 'test', 'pin')
    assert (tmp_path / 'summary.json').is_file()
