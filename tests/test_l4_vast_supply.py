import pytest

from l4_vast_supply import supply


def test_rival_supply_needs_distinct_documents_and_topic_groups():
    rows = [dict(topic=t, argument='shared ' + str(j), label=j % 2, weights='present')
            for t in ('first', 'second') for j in range(4)]
    result = supply(rows + rows)
    assert result['counts']['2'] == dict(topics=2, groups=1)
    assert not result['necessary']
    invalid = [dict(rows[0], label=1), dict(rows[-1], weights='[]')]
    result = supply(rows[:-1] + invalid)
    assert result['conflicts'] == result['empty'] == 1
    assert result['counts']['2']['groups'] == 0
    with pytest.raises(ValueError):
        supply([dict(rows[0], label=2)])
