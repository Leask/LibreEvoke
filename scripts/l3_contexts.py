"""How much TRAIN supervision survives endpoint-disjoint context panels?"""

from collections import Counter, defaultdict
import math

from l3_supply import Links, require


PARENT = '2a0460db1ab2294e5c201331ec53d3c5b7ee5785fa2ca18a54844ac269f1dc62'
PACKAGE = 'f5b7fe5d423eea90f3d3d688f6f8e7b09f56c05c4f0ba8e2e78da3f58132ad8a'
VIEWS = ('fine', 'coarse', 'strict', 'triple')
DEPTH = 5


def components(size, edges):
    """Document-only closure, including bridges through unjudged passages."""
    adj = defaultdict(set)
    for i, j in edges:
        require(0 <= j < i < size, 'Endpoint')
        adj[i].add(j)
        adj[j].add(i)
    links = Links(adj)
    for i, j in edges:
        links.link(i, j)
    labels = {i: links.find(i) for i in adj}
    # A split or excess union would disagree with this independent walk.
    remaining = set(adj)
    for start in sorted(adj):
        if start not in remaining:
            continue
        remaining.remove(start)
        stack = [start]
        while stack:
            v = stack.pop()
            require(labels[v] == start, 'Closure')
            for u in adj[v]:
                if u in remaining:
                    remaining.remove(u)
                    stack.append(u)
    return labels


def counts(row):
    """Do not train on the same family at two different levels."""
    grades = {}
    raw = [0] * 4
    for family, g in row:
        require(type(g) is int and 0 <= g <= 3, 'Grade')
        raw[g] += 1
        if grades.setdefault(family, g) != g:
            grades[family] = -1
    clean = [0] * 4
    for grade in grades.values():
        if grade >= 0:
            clean[grade] += 1
    return raw, clean, len(grades) - sum(clean)


def panels(hist):
    lo, _, mid, hi = hist
    for name, roles in zip(VIEWS, ((hi, mid), (mid + hi, lo), (hi, lo), (hi, mid, lo)), strict=True):
        if not all(roles):
            continue
        yield name, 'combinations', math.prod(roles)
        yield name, 'fixed_high', min(roles[1:])
        if len(roles) == 2:
            yield name, 'fixed_low', roles[0]
        yield name, 'disjoint', min(roles)


def ladder(distribution, population, excess):
    """Never infer sole membership using only eligible queries."""
    result = []
    totals = Counter()
    for i in range(DEPTH, 0, -1):
        totals.update(distribution[i])
        groups = len(totals)
        sole = sum(population[k] == 1 for k in totals)
        result.append(dict(required=i, topics=sum(totals.values()), groups=groups,
                           largest=max(totals.values(), default=0), sole=sole,
                           group_floor=max(0, groups - excess),
                           sole_floor=max(0, sole - excess)))
    return result[::-1]


class Survey:
    def __init__(self, population):
        self.population = population
        self.totals = Counter()
        self.distributions = defaultdict(lambda: defaultdict(Counter))
        self.n = self.conflicts = self.affected = 0

    def add(self, group, row):
        raw, clean, conflicts = counts(row)
        self.n += 1
        self.conflicts += conflicts
        self.affected += int(raw != clean)
        require(group in self.population and all(x >= y for x, y in zip(raw, clean, strict=True)),
                'Population')
        for mode, hist in [('id', raw), ('family', clean)]:
            for name, kind, value in panels(hist):
                key = (mode, name, kind)
                self.totals[key] += value
                self.distributions[key][min(DEPTH, value)][group] += 1

    def finish(self, excess):
        require(self.n == sum(self.population.values()), 'Incomplete population')
        result = {}
        for mode in ('id', 'family'):
            for name in VIEWS:
                table = result.setdefault(mode, {}).setdefault(name, {})
                for kind in ('combinations', 'fixed_high', 'fixed_low', 'disjoint'):
                    if kind == 'fixed_low' and name == 'triple':
                        continue
                    key = (mode, name, kind)
                    table[kind] = dict(total=self.totals[key],
                                       levels=ladder(self.distributions[key], self.population, excess))
        return dict(topics=self.n, groups=len(self.population), token_edges=excess,
                    affected=self.affected, conflicts=self.conflicts, views=result)


def independent(row):
    """Enumerate disjoint role lists, not grade products or greedy edges."""
    masks = defaultdict(set)
    for family, grade in row:
        masks[family].add(grade)
    ids = {g: [key for key, s in masks.items() if s == {g}] for g in range(4)}
    levels = (ids[3], ids[2], ids[0])
    groups = [levels[:2], (ids[2] + ids[3], ids[0]), levels[::2], levels]
    return {k: len(list(zip(*v))) for k, v in zip(VIEWS, groups, strict=True)}


def audit():
    """Run only under the offline supply lock with a pinned f3001 import path."""
    from l3_isolation import load_roots, order_sha, unpack
    from l3_isolation_verify import corpus_ids, read_array
    from l3_supply_run import ROOT, encode, sha
    from l3_t2_graph_run import guard
    from l3_t2_text import COLLECTION, LENGTH, source
    from l3_visibility_pilot import package, receipt
    from l3_visibility_run import PILOT, PREVIOUS, ancestors

    guard()
    folder = ROOT / 'results/f3001'
    current = receipt(folder, PARENT)
    code = package(ROOT / 'code/f3001')
    require(current['code'] == code and sha(encode(code)) == current['package'] == PACKAGE, 'Package')
    pilot, graph = ancestors(code)
    require(current['parent'] == PILOT and current['parent_roots'] == pilot['sample']['roots'],
            'Pilot')
    require(current['order'] == graph['order'] and current['input_sha256'] == graph['input_sha256'],
            'Provenance')
    table, ref = source()
    n, m = 258042, 2303643
    require(len(table) == n and order_sha(table) == current['order']['queries']
            and sum(map(len, table.values())) == 1613421, 'Topic order')
    require({**{k: v['sha256'] for k, v in ref['origins'].items()}, 'collection.tsv': COLLECTION}
            == current['input_sha256'], 'Sources')
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path and path.stat().st_size == LENGTH, 'Collection')
    ids = corpus_ids(path, graph)
    require(len(ids) == m, 'Documents')
    positions = {pid: i for i, pid in enumerate(ids)}
    del ids
    roots = load_roots(folder / 'roots.bin', current['roots'], n + m)
    base = ROOT / 'results/i3002'
    old = load_roots(base / 'roots.bin', graph['files']['roots'], n + m)
    require(all(roots[i] == roots[j] for i, j in enumerate(old)), 'Lost edge')
    edges = set()
    for name in ('exact', 'full', 'prefix'):
        keys = read_array(base, graph, name)
        require(list(keys) == sorted(set(keys)), 'Edge ordering')
        edges.update(map(unpack, keys))
    require(all(old[i + n] == old[j + n] for i, j in edges), 'Split passage')
    families = components(m, edges)
    population = Counter(roots[:n])
    require(len(population) == current['groups']['both']['query_groups'] == 206299, 'Groups')
    excess = current['document']['stats']['student']['duplicates']
    require(excess == 2424, 'Student duplicate bound')
    survey = Survey(population)
    stages = {}
    cross = Counter()
    used = bytearray(m)
    for i, entries in enumerate(table.values()):
        if i % 25000 == 0:
            guard()
        row = []
        for key, g in entries.items():
            pos = positions[key]
            used[pos] = 1
            require(old[n + pos] == old[i], 'Judged document')
            row.append((families.get(pos, pos), g))
        survey.add(roots[i], row)
        if i < 4096:
            for k, count in independent(row).items():
                cross[k] += count
            if i + 1 in (32, 256, 4096):
                require(all(cross[k] == survey.totals['family', k, 'disjoint'] for k in VIEWS),
                        'Prefix check')
                stages[str(i + 1)] = dict(cross)
    require(sum(used) == 1554600, 'Judged coverage')
    results = survey.finish(excess)
    expected = {'fine': (71781, 432425), 'coarse': (140058, 1606580), 'strict': (88375, 728214)}
    for view, (topics, comparisons) in expected.items():
        data = results['views']['id'][view]['combinations']
        require((data['levels'][0]['topics'], data['total']) == (topics, comparisons), 'Denominators')
    require(results['views']['id']['triple']['disjoint']['levels'][0]['topics'] == 56791, 'Triples')
    require(receipt(folder, PARENT) == current and receipt(base, PREVIOUS) == graph, 'Source drift')
    return dict(parent=PARENT, graph=PREVIOUS, sources=current['input_sha256'], prefix=stages,
                passage_groups=m - len(families) + len(set(families.values())), edge_count=len(edges),
                survey=results)
