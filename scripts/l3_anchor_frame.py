"""Can disjoint fine contexts share a separate, explicitly judged zero?"""

from collections import Counter, defaultdict
from itertools import islice
import sys

from l3_contexts import PACKAGE, PARENT, components, counts, independent
from l3_supply import require


PREDECESSOR = '3ef487a9af391e3f4dae5012aefd90be39d721a32f621a35fdbca40c67747175'
STAGES = (32, 256, 4096)


def view(row, labels):
    projected = [(labels.get(pos, pos), grade) for pos, grade in row]
    _, hist, mixed = counts(projected)
    roles = defaultdict(set)
    for key, grade in projected:
        roles[grade].add(key)
    distinct = [roles[g].difference(*(roles[j] for j in range(4) if j != g)) for g in range(4)]
    require(hist == list(map(len, distinct)), 'Inconsistent family grades')
    fine = min(hist[2:])
    require(fine == independent(projected)['fine'], 'Disjoint capacity')
    enough = fine >= 3 and hist[0] >= 1
    slots = [x for g, n in ((3, 3), (2, 3), (0, 1)) for x in islice(distinct[g], n)]
    require(enough == (len(set(slots)) == 7), 'Endpoint collision')
    return hist, mixed


def frame(rows, owners, edges, tokens, stages=()):
    """Use complete document components, not just the judged vertices."""
    require(set(rows) == set(owners.values()) and set(tokens) == set(owners), 'Partial frame')
    size = max(owners) + 1
    for i, j in edges:
        require(i in owners and j in owners and owners[i] == owners[j], 'Passage crossing')
    original = components(size, edges)
    first, extra = {}, set()
    for i in sorted(tokens):
        key = tokens[i]
        require(type(key) is bytes and key, 'Token payload')
        j = first.setdefault(key, i)
        if i != j:
            require(owners[i] == owners[j], 'Visible crossing')
            extra.add((i, j))
    merged = components(size, edges | extra)
    changed = sum(merged.get(i, i) != original.get(i, i) for i in owners)
    views = [Counter(), Counter()]
    prefix = {}
    judged = set()
    for t, (group, row) in enumerate(rows.items(), 1):
        for pos, _ in row:
            require(owners.get(pos) == group and pos not in judged, 'Endpoint identity')
            judged.add(pos)
        previous = None
        for counts_by_group, labels in zip(views, (original, merged), strict=True):
            hist, mixed = view(row, labels)
            if previous is None:
                require(min(hist[2:]) >= 3, 'Ineligible outer group')
            else:
                require(all(x >= y for x, y in zip(previous, hist, strict=True)), 'Gained a pure family')
                counts_by_group['changed'] += hist != previous
            previous = hist
            counts_by_group['mixed'] += mixed
            counts_by_group['topics'] += 1
            if min(hist[2:]) < 3:
                counts_by_group['lost_depth'] += 1
                continue
            counts_by_group['zero_' + str(min(hist[0], 3))] += 1
            counts_by_group['eligible'] += hist[0] > 0
        if t in stages:
            prefix[str(t)] = [c['eligible'] for c in views]
    require(len(prefix) == len(stages), 'Incomplete prefixes')
    for v in views:
        require(v['eligible'] == sum(v['zero_' + str(j)] for j in range(1, 4))
                and v['eligible'] + v['lost_depth'] + v['zero_0'] == len(rows), 'Accounting')
    names = ('topics', 'mixed', 'zero_0', 'zero_1', 'zero_2', 'zero_3', 'lost_depth', 'eligible')
    before, after = [{k: v[k] for k in names} for v in views]
    return dict(documents=len(owners), judged=len(judged), background=len(owners) - len(judged),
                passage_edges=len(edges), token_edges=len(extra),
                background_token_edges=sum(i not in judged or j not in judged for i, j in extra),
                changed_representatives=changed, changed_topics=views[1]['changed'],
                before=before, after=after, prefix=prefix)


def complete_groups(table, positions, roots, edges):
    n = len(table)
    families = components(len(positions), edges)
    population = Counter(roots[:n])
    sole = {}
    eligible = 0
    for i, entries in enumerate(table.values()):
        row = [(positions[key], g) for key, g in entries.items()]
        require(all(roots[n + p] == roots[i] for p, _ in row), 'Lost judgment')
        _, pure, _ = counts([(families.get(p, p), g) for p, g in row])
        if min(pure[2:]) >= 3:
            eligible += 1
            if population[roots[i]] == 1:
                sole[roots[i]] = row
    owners = {i: g for i, g in enumerate(roots[n:]) if g in sole}
    subset = {(i, j) for i, j in edges if i in owners or j in owners}
    return eligible, sole, owners, subset


def tokenize(tok, stream):
    from l3_t2_graph_run import guard
    from l3_visibility import payload, raw_inputs, witness

    data = {}
    it = iter(stream)
    while block := list(islice(it, 16)):
        if len(data) % 4096 == 0:
            guard()
        positions, texts = zip(*block, strict=True)
        words = raw_inputs(tok, texts)
        witness(tok, texts, 'document', words)
        for pos, ids in zip(positions, words, strict=True):
            require(ids and pos not in data, 'Empty or repeated document')
            data[pos] = payload(ids, 'document')
    return data


def audit():
    from l3_isolation import load_roots, order_sha, unpack
    from l3_isolation_verify import corpus_ids, read_array
    from l3_supply_run import ROOT, encode, sha
    from l3_t2_graph_run import guard
    from l3_t2_text import COLLECTION, LENGTH, source
    from l3_visibility_pilot import package, receipt, student_pins, tokenizer
    from l3_visibility_run import PREVIOUS, ancestors, records

    guard()
    root = ROOT / 'results'
    prior = receipt(root / 'contexts3001', PREDECESSOR)['result']
    current = receipt(root / 'f3001', PARENT)
    code = package(ROOT / 'code/f3001')
    require(current['code'] == code and sha(encode(code)) == current['package'] == PACKAGE, 'Package')
    pilot, graph = ancestors(code)
    require(prior['parent'] == PARENT and prior['graph'] == PREVIOUS, 'Chain')
    table, ref = source()
    path = ROOT / 'cache/t2' / COLLECTION
    require(path.resolve() == path and path.stat().st_size == LENGTH, 'Collection')
    origins = {k: v['sha256'] for k, v in ref['origins'].items()}
    require({**origins, 'collection.tsv': COLLECTION} == graph['input_sha256']
            == current['input_sha256'] == prior['sources'], 'Input drift')
    n, m = 258042, 2303643
    require(current['order'] == graph['order'] and order_sha(table) == graph['order']['queries']
            and len(table) == n and sum(map(len, table.values())) == 1613421, 'Query order')
    positions = {key: i for i, key in enumerate(corpus_ids(path, graph))}
    require(len(positions) == m, 'Document universe')
    roots = load_roots(root / 'f3001/roots.bin', current['roots'], n + m)
    require(len(set(roots[:n])) == 206299, 'Outer groups')
    edges = {unpack(k) for key in ('exact', 'full', 'prefix')
             for k in read_array(root / 'i3002', graph, key)}
    require(len(edges) == prior['edge_count'] == 45063
            and all(roots[n + i] == roots[n + j] for i, j in edges), 'Passage edges')
    eligible, rows, owners, subset = complete_groups(table, positions, roots, edges)
    level = prior['survey']['views']['family']['fine']['disjoint']['levels'][2]
    require(eligible == level['topics'] == 9400 and len(rows) == level['sole'] == 5171, 'Cohort')
    require(7 <= len(owners) <= 150000, 'Token budget')
    del table, positions, roots
    tok, versions = tokenizer()
    require(versions == current['versions'] == pilot['versions'], 'Runtime')
    data = records(path, 0, m, COLLECTION, graph['order']['documents'], wanted=owners)
    tokens = tokenize(tok, data)
    result = frame(rows, owners, subset, tokens, STAGES)
    student_pins()
    guard()
    require(not sys.modules['torch'].cuda.is_initialized(), 'GPU activity')
    require(result['after']['eligible'] <= result['before']['eligible']
            and result['after']['lost_depth'] <= prior['survey']['token_edges'], 'Unexpected counts')
    return dict(parent=PREDECESSOR, sources=prior['sources'], versions=versions, groups=eligible,
                frame=result, permits_design=result['after']['eligible'] >= 512)
