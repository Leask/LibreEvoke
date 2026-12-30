"""Streaming comparison of exact input identities. No content or per-row output."""

from array import array
from collections import Counter
from itertools import islice

from l3_supply import require
from l3_visibility import CONTENT, Identity, ROLES, VIEWS, dual, payload
from l3_visibility_effect import check_nested


def unlimited(ids, role):
    words = array('I', [2, ROLES[role]])
    words.extend(ids)
    words.append(1)
    return words.tobytes()


def batches(records, role, tok):
    it = iter(records)
    while block := list(islice(it, 16)):
        pos, text = zip(*block, strict=True)
        a, b = dual(tok, list(text), role, verify=True)
        yield from zip(pos, a, b, strict=True)


def identify(tok, records, role, start, count):
    tables = {name: (Identity(), Identity()) for name in VIEWS}
    changed = Counter()
    n = 0
    for i, x, y in batches(records, role, tok):
        require(i == start + n, 'Source order')
        n += 1
        changed['raw'] += int(x != y)
        changed['limited'] += int(x[:CONTENT] != y[:CONTENT])
        for name, ids in zip(VIEWS, (x, y), strict=True):
            raw, cut = tables[name]
            data = payload(ids, role)
            raw.add(i, unlimited(ids, role) if len(ids) > CONTENT else data, len(ids))
            cut.add(i, data, len(ids))
    require(n == count, 'Source count')
    stats, groups = {}, {}
    for name, (raw, cut) in tables.items():
        before, after = raw.finish(), cut.finish()
        check_nested(raw.same, cut.same)
        require(all(before[k] == v for k, v in after.items() if k != 'duplicates'), 'Totals')
        stats[name] = dict(after, raw_duplicates=before['duplicates'])
        groups[name] = raw.same, cut.same
    return groups, dict(stats=stats, changed=dict(changed))


class Readback:
    """Verify every digest hit in a second ordered pass, dropping completed classes."""

    def __init__(self, edges):
        self.edges = edges
        self.pending = Counter(edges.values())
        self.cache = {}
        self.matched = 0

    def accept(self, i, ids, role, limited):
        if i not in self.pending and i not in self.edges:
            return
        data = payload(ids, role) if limited else unlimited(ids, role)
        if i in self.pending:
            require(i not in self.cache, 'Repeated center')
            self.cache[i] = data
        else:
            j = self.edges[i]
            require(j in self.cache and self.cache[j] == data, 'False digest match')
            self.matched += 1
            self.pending[j] -= 1
            if not self.pending[j]:
                del self.cache[j], self.pending[j]

    def finish(self):
        require(not self.cache and not self.pending and self.matched == len(self.edges), 'Replay coverage')
        return self.matched


def readback(tok, source, role, groups):
    wanted = set()
    checks = {}
    for key, pair in groups.items():
        checks[key] = [Readback(edges) for edges in pair]
        for edges in pair:
            wanted.update(edges)
            wanted.update(edges.values())
    seen, last = 0, -1
    if wanted:
        for i, x, y in batches(source(wanted), role, tok):
            require(last < i and i in wanted, 'Replay order')
            last = i
            seen += 1
            for name, ids in zip(VIEWS, (x, y), strict=True):
                for j, check in enumerate(checks[name]):
                    check.accept(i, ids, role, bool(j))
    require(seen == len(wanted), 'Readback rows')
    return dict(rows=seen, comparisons={k: [v.finish() for v in pair] for k, pair in checks.items()})
