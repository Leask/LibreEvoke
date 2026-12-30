from copy import deepcopy

import pytest

from l4_argkp import counts, inventory


def source():
    base = dict(topic='theme', stance='1')
    docs = [dict(base, arg_id=k, argument=k) for k in ('A', 'B', 'C')]
    queries = [dict(base, key_point_id=k, key_point=k) for k in ('X', 'Y')]
    labels = [dict(key_point_id=q, arg_id=d, label=str(int(i == j)))
              for i, q in enumerate('XY') for j, d in enumerate('AB')]
    return docs, queries, labels


def test_switch_and_ambiguous():
    a, q, l = source()
    docs, rows, info = inventory(a, q, l)
    assert inventory(a[::-1], q[::-1], l[::-1]) == (docs, rows, info)
    assert len(docs) == 3 and counts(rows)['rectangles'] == 1
    l.pop()
    _, rows, _ = inventory(a, q, l)
    assert counts(rows)['rectangles'] == 0
    assert rows[1]['negative'] == [0] and not rows[1]['positive']


def test_text_collision_and_alias():
    a, q, l = source()
    a[1]['argument'] = 'Ａ!'
    a.append(dict(a[0], topic='different', arg_id='D'))
    _, _, info = inventory(a, q, l)
    assert info['conflicts'] == 2 and info['groups'] == 1


def test_invalid_or_mismatched_label():
    a, q, l = source()
    for change in ({'arg_id': 'unknown'}, {'label': '2'}, l[1]):
        bad = deepcopy(l)
        bad[0].update(change)
        with pytest.raises(ValueError):
            inventory(a, q, bad)
    a[0]['stance'] = '-1'
    with pytest.raises(ValueError):
        inventory(a, q, l)
