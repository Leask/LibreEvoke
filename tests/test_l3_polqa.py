"""A second, explicit enumeration over PolQA TRAIN or invented rows."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import unicodedata
import unittest

from l3_polqa import CONTRASTS, account, bias, eligible, enough, fetch, rows


def norm(s):
    return ' '.join(''.join(c if c.isalnum() or c == '_' else ' '
                            for c in unicodedata.normalize('NFKC', s).casefold()).split())


def independent(data):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = defaultdict(set)
    items, bodies = defaultdict(list), defaultdict(set)
    qs = set()
    for q, question, pid, wiki, _, source, label, _ in data:
        graph['q', norm(question)].add(q)
        qs.add(q)
        if pid:
            a, _ = pid.split('-')
            graph['article', a].add(q)
            if norm(wiki):
                graph['body', norm(wiki)].add(q)
            bodies[pid].add(wiki)
            items[q, pid].append((label, source))
    ids = sorted(qs)
    index = {q: i for i, q in enumerate(ids)}
    pairs = [(index[min(g)], index[q]) for g in graph.values() for q in g]
    n = len(ids)
    matrix = coo_matrix(([1] * len(pairs), tuple(zip(*pairs))), shape=(n, n))
    _, group = connected_components(matrix, directed=False)
    owner = {}
    roots = {q: owner.setdefault(group[i], q) for i, q in enumerate(ids)}
    keep = defaultdict(list)
    signs = Counter()
    for (q, pid), notes in items.items():
        if len(bodies[pid]) != 1 or not all(map(norm, bodies[pid])):
            continue
        if min(notes)[0] == max(notes)[0]:
            origins = ''.join(sorted({s for _, s in notes}))
            grade = notes[0][0]
            keep[q].append((origins, grade, pid))
            signs[origins + str(grade)] += 1
    banks = defaultdict(list)
    biases = defaultdict(list)
    for q in ids:
        for origins in (*'HNZ', *CONTRASTS):
            for mode in ('exclusive', 'inclusive'):
                columns = [[p for tags, g, p in keep[q]
                            if (s == tags if mode == 'exclusive' else s in tags) and g == label]
                           for s in origins for label in (0, 1)]
                for rule in ('passage', 'article'):
                    article = rule == 'article'
                    for variant in product(*columns):
                        if len({p.partition('-')[0] if article else p
                                for p in variant}) == len(columns):
                            banks[origins + '_' + mode + '_' + rule].append((q, roots[q]))
                            break
        for high, low in ('HN', 'HZ', 'ZN'):
            pairs = [(a, b) for a, g, _ in keep[q] for b, h, _ in keep[q]
                     if g > h and a in (high, low) and b in (high, low)]
            plus, minus = pairs.count((high, low)), pairs.count((low, high))
            if plus + minus:
                ties = len(pairs) - plus - minus
                biases[high + low].append((plus, minus, ties))
    rank = {k: sha256(json.dumps(v).encode()).hexdigest() for k, v in banks.items()}
    rank['all'] = sha256(json.dumps(sorted(roots.items())).encode()).hexdigest()
    checks = {}
    for key, v in biases.items():
        checks[key] = dict(wins=sum(x for x, _, _ in v), losses=sum(y for _, y, _ in v),
                           ties=sum(z for _, _, z in v), queries=len(v),
                           macro=sum((x + z / 2) / (x + y + z) for x, y, z in v) / len(v),
                           cross_only=sum(x / (x + y) for x, y, _ in v) / len(v),
                           both_directions=sum(x * y > 0 for x, y, _ in v))
    return dict(rank=rank, usable=signs, source_only=checks)


class AuditTests(unittest.TestCase):
    def test_shared_and_repeated(self):
        a = (1, 'Who', '9-0', 'a', 'A', 'H', 1, 0)
        records = [a, a, (*a[:5], 'Z', 1, 1),
                   (1, 'Who', '8-1', 'b', 'B', 'N', 0, 0)]
        counts, slates, _ = account(records)
        self.assertEqual(counts['usable'], {'HZ1': 1, 'N0': 1})
        self.assertEqual(counts['counts']['source_edges'], 3)
        self.assertEqual(bias(slates, 'H', 'N')['queries'], 0)

    def test_conflicts_still_bridge(self):
        rows = [(1, 'who', '2-1', 'one', 'alt', 'Z', 0, 0),
                (1, 'who', '2-1', 'one', 'alt', 'N', 1, 0),
                (2, 'where', '2-8', 'two', 'alt', 'H', 1, 0),
                (3, 'what', '1-3', 'Two.', 'alt', 'H', 1, 0),
                (4, 'What?', '', '', 'alt', 'N', 0, 0)]
        counts, slates, roots = account(reversed(rows))
        self.assertEqual(slates[1], [])
        self.assertEqual(counts['counts']['label_conflicts'], 1)
        self.assertEqual(set(roots.values()), {1})
        self.assertEqual(eligible(slates, roots)['complete']['largest'], 4)

    def test_assignment(self):
        b = {('N', 1): ['7-0'], ('N', 0): ['7-3'], ('Z', 1): ['8-4'],
             ('Z', 0): ['9-5', '10-2']}
        self.assertTrue(enough(b, 'NZ', False))
        self.assertFalse(enough(b, 'NZ', True))
        b['N', 1].append('9-5')
        self.assertTrue(enough(b, 'NZ', True))

    def test_source_prior(self):
        slates = {1: [('1-1', 'N', 1), ('1-2', 'Z', 0), ('2-3', 'N', 0)],
                  2: [('1-4', 'N', 0), ('9-2', 'Z', 1)]}
        b = bias(slates, 'Z', 'N')
        self.assertEqual(b['macro'], .625)
        self.assertEqual(b['cross_only'], .5)


if __name__ == '__main__':
    data = list(rows(fetch()))
    print(json.dumps(independent(reversed(data)), sort_keys=True))
