from l4_ps_encode import questions


def test_counterfactual_triplet():
    a, b, both = questions([dict(group='G', claim='abc', sides=[[2, 4], [1, 3]], dev=True)])
    assert a['positive'] == b['negative'] == [2, 4]
    assert b['positive'] == a['negative'] == [1, 3]
    assert both['positive'] == [1, 2, 3, 4] and not both['negative']
    assert all(r['dev'] and r['query'].endswith(': abc') for r in (a, b, both))
