from l4_quest import audit, grade


def test_quest_explicit_cannot_infer_from_omission():
    rows = [
        dict(query='this', docs=['A', 'B'],
             metadata=dict(relevance_ratings={'A': [3], 'C': [0, 1]}, attributions={'A': [{'y': 'x'}]})),
        dict(query='another', docs=['A'], metadata=dict(relevance_ratings={'A': [2], 'D': 0})),
        dict(query='different', docs=['E'], metadata=dict(relevance_ratings={'F': [0]})),
    ]
    result = audit(rows)
    assert result['paired'] == 2 and result['paired_groups'] == 1
    assert result['annotated_groups'] == 1
    assert grade([0, 3]) == 'mixed' and grade([]) == grade('0') == 'unmapped'
    assert grade(['Definitely relevant', 'Likely relevant']) == 'high'
    assert grade(['Likely not relevant']) == 'low'
    assert grade(['Definitely not relevant', 'Likely relevant']) == 'mixed'
