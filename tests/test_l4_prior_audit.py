"""Guard against inflated prefix counts and seed-level budget averaging."""

import numpy as np
import pytest

from l4_prior_audit import decision, interval, verify_path
from l4_prior_final import SinglePanel
from l4_prior_labels import queries


def test_multi_character_panel_is_one_fold_and_one_file_stem(monkeypatch):
    files = []

    def read(folder, name):
        files.append(name)
        return dict(base=np.zeros((96, 3)))

    monkeypatch.setattr('l4_prior_labels.load', read)
    label = SinglePanel('next')
    assert queries(None, label)[0]['base'].shape == (96, 3)
    assert files == ['next0', 'next1']
    assert f'{label}41301' == 'next41301'


def test_ratio_resamples_whole_claims_and_keeps_missing_counts():
    draws = np.array([[0, 0], [1, 1], [0, 1]])
    assert interval(np.array([2, 0]), draws, np.array([4, 0])) == [.5, .5, .5, 1]
    assert interval(np.zeros(2), draws, np.zeros(2)) is None


def test_repeated_or_empty_slots_cannot_pass_the_budget():
    c = np.array([[1, 2, -1, 0]], np.int8)
    verify_path(c, np.array([[2, 1, 0]], np.uint8))
    for bad in [[0, 1, 1], [1, 0, 3], [0, 2, 4]]:
        with pytest.raises(ValueError):
            verify_path(c, np.array([bad], np.uint8))


def test_single_seed_cost_regression_vetoes_promotion():
    gain = [1., .1, 1., 0]
    results = {m: dict(contrast=[gain] * 3) for m in 'SGR'}
    results['C'] = {'gate-F': [gain, gain], 'gate-G': [gain, gain]}
    stats = {a: dict(pairs=0, work=dict(total=20, p95=7)) for a in ('gateC', 'gateG')}
    summary = dict(comparison=results, seeds={'a': stats})
    assert decision(summary)['promoted']
    stats['gateC']['work']['p95'] = 8
    assert not decision(summary)['promoted']
