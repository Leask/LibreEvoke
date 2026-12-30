"""New frames preserve the claim and have no access to its judgments."""

import pytest

from l4_views import direction, rephrase, request


@pytest.mark.parametrize('view', ['B', 'C'])
def test_direction_is_syntax_not_the_claim_or_labels(view):
    claim = 'Why might someone disagree with it?'
    rows = [dict(query=request(i, claim), dev=False) for i in range(3)]
    variants = rephrase(rows, view)
    assert [direction(r['query']) for r in variants] == [1, -1, 0]
    assert all(claim in r['query'] for r in variants)
    assert variants[2] == rows[2]
    assert direction('Consider the claim: example') == 0
    rows[1]['dev'] = True
    with pytest.raises(ValueError, match='fit claim'):
        rephrase(rows, view)
