import json

from l4_perspectrum import panel


def rows(n):
    return [dict(metadata=json.dumps(dict(claim_id=i, perspective_id=p, native_cluster=[p],
                                          votes=[1, 2, 0, 0, 0])),
                 sentence1=f'thesis {i}', sentence2='perspective ' + str(p),
                 labels='SUPPORT' if j < 2 else 'UNDERMINE')
            for i in range(n) for j in range(4) for p in [i * 4 + j]]


def test_shared_ids_join_groups_and_cannot_raise_supply():
    data = rows(48)
    docs, claims, info = panel(data)
    assert info['admitted'] and info['fit']['groups'] == 32 and info['dev']['groups'] == 16
    assert len(docs) == 192 and len(claims) == 48
    data[0]['metadata'] = json.dumps(dict(claim_id=0, perspective_id=0, native_cluster=[0, 7],
                                          votes=[2, 2, 0, 0, 0]))
    assert panel(data)[2]['eligible'] == 47
    assert not panel(data)[2]['admitted']


def test_conflicting_normalized_text_is_not_a_judgment():
    data = rows(2)
    data[3]['sentence2'] = data[0]['sentence2'].upper()
    assert panel(data)[2]['conflicts'] == 1
