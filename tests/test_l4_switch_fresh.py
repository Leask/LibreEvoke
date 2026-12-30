"""No reusing the first families, and no averaging out one seed's excess work."""

import json

import numpy as np
import pytest

from l4_switch_fresh import ARMS, SIDES, compare, digest, select


def test_pick_excludes_legacy_groups_and_rechecks_labels():
    docs, records, good = [], [], set()
    seq = sorted('abc', key=lambda r: digest('L410:group:' + r))
    for i, group in enumerate(seq):
        for side, label in enumerate(SIDES):
            for k in range(2):
                text = group + str(side) + str(k)
                docs.append(dict(text=text, group=group))
                meta = dict(claim_id=group, native_cluster=[text])
                records.append(dict(sentence1=group, sentence2=text, labels=label,
                                    metadata=json.dumps(meta)))
                if i != 1 or not side:
                    good.add((group, text, label))
    prior = [dict(group=seq[0], claim=seq[0], sides=[[0, 1], [2, 3]], dev=False)]
    fresh = select(records, docs, prior, good, n=1)
    assert fresh == [dict(group=seq[2], claim=seq[2], sides=[[8, 9], [10, 11]], dev=False)]
    with pytest.raises(ValueError, match='Group drift'):
        select(records, docs, [dict(prior[0], claim='changed')], good, n=1)


def test_tail_overage_fails_even_with_high_d10():
    metrics = {k: np.zeros((32, 2)) for k in ARMS}
    metrics['E'][:, 0] = 1.
    scores = {k: dict(pairs=0, work=dict(total=8, p95=2)) for k in 'EO'}
    runs = {'seed': dict(stats=scores)}
    assert compare(runs, [metrics])['admitted']
    scores['E']['work']['p95'] += 1
    assert not compare(runs, [metrics])['admitted']
