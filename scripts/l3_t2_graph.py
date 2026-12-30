"""TRAIN-only document bridges, graded reversals and query variants."""

from collections import Counter, defaultdict
from itertools import product

from l3_supply import Links, near_edges, require


def sizes(links, cohort):
    counts = Counter(links.find(q) for q in cohort)
    two = sorted(counts.values(), reverse=True)[:2] + [0, 0]
    return dict(groups=len(counts), largest=two[0], second=two[1],
                singles=sum(n == 1 for n in counts.values()),
                squares=sum(n * n for n in counts.values()))


def summaries(links, cohorts):
    return {name: sizes(links, cohort) for name, cohort in cohorts.items()}


def document_cuts(adj, targets, root):
    """Largest remaining target block per PID, in one iterative DFS.

    Query nodes are (0, q); document nodes are (1, p). A DFS child that
    cannot reach above its parent contributes a separate target block.
    All other targets remain connected on the parent side of that cut.
    """
    require(root in adj and root[0] == 0 and targets <= adj.keys(), 'Graph root')
    first, low = {root: 0}, {root: 0}
    mass = {root: int(root in targets)}
    detached, biggest, cuts = Counter(), Counter(), {}
    stack = [(root, iter(adj[root]))]
    while stack:
        node, children = stack[-1]
        child = next(children, None)
        if child is not None:
            if child not in first:
                first[child] = low[child] = len(first)
                mass[child] = int(child in targets)
                stack.append((child, iter(adj[child])))
            elif len(stack) == 1 or stack[-2][0] != child:
                low[node] = min(low[node], first[child])
            continue
        stack.pop()
        if node[0] == 1:
            cuts[node[1]] = max(biggest[node], len(targets) - detached[node])
        if stack:
            parent = stack[-1][0]
            low[parent] = min(low[node], low[parent])
            mass[parent] += mass[node]
            if low[node] >= first[parent]:
                detached[parent] += mass[node]
                biggest[parent] = max(biggest[parent], mass[node])
    require(len(first) == len(adj) and mass[root] == len(targets), 'Graph not connected')
    return cuts


def giant(rows, links, clean):
    counts = Counter(links.find(q) for q in clean)
    key = min(counts, key=lambda k: (-counts[k], k))
    members = [q for q in rows if links.find(q) == key]
    target = clean.intersection(members)
    freq = Counter(p for q in members for p in rows[q])
    graph = {(0, q): [] for q in members}
    grades = defaultdict(Counter)
    direct = Links(target)
    for q in members:
        for p, g in rows[q].items():
            if freq[p] >= 2:
                graph[0, q].append((1, p))
                graph.setdefault((1, p), []).append((0, q))
                grades[p][g] += 1
                if q in target:
                    direct.add(q, p)
    cuts = document_cuts(graph, {(0, q) for q in target}, (0, key))
    best = min(cuts.values(), default=len(target))
    remaining = sizes(direct, target)
    return dict(queries=len(members), targets=len(target), pids=len(freq),
                shared=len(grades), degree=max((freq[p] for p in grades), default=0),
                shared_grades=dict(sum(grades.values(), Counter())),
                explicit_zero_only=sum(set(g) == {0} for g in grades.values()),
                positive_bearing=sum(bool(g[2] or g[3]) for g in grades.values()),
                opposite=sum(bool(g[0] and (g[2] or g[3])) for g in grades.values()),
                articulating=sum(n < len(target) for n in cuts.values()),
                min_remaining=best, bottleneck=best * 2 <= len(target),
                direct=remaining, bridges_matter=remaining['largest'] * 2 <= len(target))


def reversals(rows, bad, high, low):
    """Count exact PID reversals only; alias links are for isolation."""
    labels = Counter()
    for q, row in rows.items():
        if q not in bad:
            for p, g in row.items():
                if g in high:
                    labels[p] |= 1
                elif g in low:
                    labels[p] |= 2
    both = {p for p, bits in labels.items() if bits == 3}
    orientations = defaultdict(list)
    for q, row in rows.items():
        if q not in bad:
            winners = [p for p, g in row.items() if g in high and p in both]
            losers = [p for p, g in row.items() if g in low and p in both]
            for a, b in product(winners, losers):
                orientations[a, b].append(q)
    topics = set()
    pairs = 0
    for (a, b), queries in orientations.items():
        if a < b and (b, a) in orientations:
            pairs += 1
            topics.update(queries)
            topics.update(orientations[b, a])
    return dict(bipolar_pids=len(both), pairs=pairs, topics=len(topics)), topics


def compact(queries, links):
    representatives = {}
    joined = 0
    for q, text in queries.items():
        key = ''.join(c for c in text if c.isalnum())
        if key:
            joined += links.link(q, representatives.setdefault(key, q))
    return representatives, joined


def edits(words, links):
    """Exact distance one. Substitution must delete the SAME position."""
    joined = 0
    by_length = defaultdict(list)
    for word in words:
        if len(word) >= 8:
            by_length[len(word)].append(word)
    for length, group in by_length.items():
        seen = {}
        for word in group:
            q = words[word]
            for j in range(length):
                short = word[:j] + word[j + 1:]
                if length > 8 and short in words:
                    joined += links.link(q, words[short])
                other = seen.setdefault((j, short), q)
                if other != q:
                    joined += links.link(q, other)
    return joined


def analyze(rows, docs, queries, primary, triple, bad):
    clean = triple - bad
    cohorts = dict(primary=primary, clean_triple=clean)
    flipped = {}
    for name, high, low in [('coarse', {2, 3}, {0}), ('fine', {3}, {2})]:
        flipped[name], cohorts[name] = reversals(rows, bad, high, low)
    links = Links(rows)
    stages, merges = {}, {}

    def record(name, joined):
        stages[name] = summaries(links, cohorts)
        merges[name] = joined
        if len(stages) > 1:
            prev = list(stages.values())[-2]
            for group, now in stages[name].items():
                require(now['squares'] >= prev[group]['squares']
                        and now['groups'] <= prev[group]['groups'], 'Component regression')

    for j, step in enumerate(('pid', 'full', 'prefix')):
        joined = 0
        for q, row in rows.items():
            for p in row:
                value = p if j == 0 else docs[p][j - 1]
                if value is not None:
                    joined += links.add(q, value)
        links.first.clear()
        record(step, joined)
        if step == 'pid':
            hub = giant(rows, links, clean)
    record('grams', sum(links.link(a, b) for a, b in near_edges(queries)))
    words, joined = compact(queries, links)
    record('compact', joined)
    record('edit', edits(words, links))
    for name in flipped:
        flipped[name]['scale'] = stages['edit'][name]['groups'] >= 256
    return dict(stages=stages, merges=merges, hub=hub, reversals=flipped)
