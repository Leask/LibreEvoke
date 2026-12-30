from l4_direction import inventory


def test_both_claims_require_independent_reasons():
    rows = [('1', 'health reasons', 'keep cats', 'cats'),
            ('2', 'low cost', 'keep cats', 'cats'),
            ('3', 'fur', 'ban cats', 'cats'),
            ('4', 'allergy', 'ban cats', 'cats')]
    assert inventory(rows)[2]['groups'] == 1
    assert not inventory(rows[:-1] + [rows[-2]])[2]['groups']
    assert not inventory(rows + [('1', 'third', 'ban cats', 'cats')])[2]['groups']
    other = [(a, b + ' there', c + ' also', 'dogs') for a, b, c, _ in rows]
    assert inventory(rows + other)[2]['groups'] == 1
