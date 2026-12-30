"""Check counterfactual inputs and decision rules."""

from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l1216_companions import transfer
from l1234_pairinputs import ARMS, design, judgments, side


def test_substitute_query_does_not_read_self_partner_products_or_label():
    rng = np.random.default_rng(1234)
    n = 314
    data = dict(qi=np.stack([rng.permutation(90)[:64] for _ in range(2 * n)]),
                qw=rng.uniform(.1, .8, (2 * n, 64)).astype('e').astype(float),
                di=np.stack([rng.permutation(90)[:32] for _ in range(10 * n)]),
                dw=rng.uniform(.1, .8, (10 * n, 32)).astype('e').astype(float),
                target=np.ones(n))
    w = data['qw'][0]
    prior = transfer(data['qi'][0], w, w)[0]
    before, coeff, _ = side(design(data, 1), data, 0, prior)
    data['target'][0] = -1.
    data['qw'][1] *= 2.
    data['qi'][1] = data['qi'][1, ::-1]
    data['di'][:2] = data['di'][1::-1]
    after, changed, _ = side(design(data, 1), data, 0, prior)
    assert not np.array_equal(coeff[0], changed[0])
    assert np.array_equal(coeff[1], changed[1])
    for k in ('copy', 'neither'):
        assert np.array_equal(before[k], after[k])


def test_interaction_and_private_retention():
    s = {k: dict(wins=2, net=1, private=4) for k in ARMS}
    s['both']['wins'] = 7
    s['products'].update(wins=5, net=2)
    s['copy'].update(wins=4, net=3)
    g = judgments(s)
    assert g['independent'] and g['products'] and not g['partner']
    assert g['interaction']['wins'] == 2
    s['copy']['private'] -= 1
    assert not judgments(s)['independent']
