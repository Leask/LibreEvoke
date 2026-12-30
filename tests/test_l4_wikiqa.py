"""No benchmark data in these fixtures."""

import pytest

from l4_wikiqa import Groups, digest, inventory


def sample(i, y):
    return [dict(question_id=f'Q{i}', question=f'What is z{i}?',
                 document_title=f'Topic {i}', answer=f'z{i} {j}.', label=v)
            for j, v in enumerate(y)]


def test_transitive():
    g = Groups('abcde')
    for k, raw in zip('abcd', ['a b c d', 'e d c b a', 'e d b a', 'b c d'], strict=True):
        g.link(k, 'question', raw, near=True)
    g.link('e', 'question', 'Ａ B C d!', near=True)
    assert [g.root(k) for k in 'abcde'] == list('aaada')


def test_unjudged_and_conflict():
    rows = sample(1, [0, 1, 1, 0])
    rows[2]['answer'], rows[3]['answer'] = [r['answer'] for r in rows[:2]]
    data, stats = inventory(rows + sample(2, [0, 0, 0]))
    assert stats['counts']['conflict_docs'] == 1
    assert len(data['docs']) == 3
    assert not data['train'] and not data['dev']
    assert all(x['id'] != 'Q1' for x in data['null'])
    with pytest.raises(ValueError):
        inventory(sample(1, [-1]))


def test_split_and_order():
    rows = [row for i in range(800) for row in sample(i, [0, int(i < 700), 0])]
    data, stats = inventory(rows)
    assert [len(data[k]) for k in ('train', 'dev', 'null')] == [144, 96, 16]
    assert stats['panels']['train']['contrast'] == stats['panels']['train']['graded'] == 144
    hashes = list(map(digest, data['docs']))
    assert hashes == sorted(set(hashes))
    seen = set()
    for role in ('train', 'dev', 'null'):
        for item in data[role]:
            assert item['group'] not in seen
            seen.add(item['group'])
            assert all(data['train_mask'][int(i)] == (role != 'dev') for i in item['marks'])
    for row in rows:
        row['label'] = 1 - row['label']
    changed, _ = inventory(rows)
    assert data['docs'] == changed['docs']
    assert data['train_mask'] == changed['train_mask']
