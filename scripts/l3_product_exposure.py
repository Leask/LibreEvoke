"""Rebuild the partial ESCI TRAIN veto in memory. No admission path."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


GRAPH = 'locales-v1200'
SLATES = 'freshslates-v1244'
BANKS = 'banks-v1131'
CLOSURE = 'bankclosure-v1254'
US = 'i3701'
PINS = {
    GRAPH: 'e59d2a4be24042da63022d844819eeea051947064f5da6afd637c8111ce3c4f0',
    SLATES: 'a7264040a79c51e46d23dfbcc046203a30b6af9a0e256cc9dc7700cf0e633565',
    BANKS: '32b81cafdb2f553f0f521c5766ebb8ba2be615128d30ec4ad959c3dfe347806d',
    CLOSURE: '0b682fa9651bf8a40580c907914217f238d9ecacac185c3eb43241b0608fe47d',
    US: 'b68789131f8d9530bc7e656165e8b85514be70e80aa2bcbd087dffc19e52fc97',
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pinned(path, expected):
    check(path.resolve() == path and path.is_file(), 'Unexpected identity path')
    buf = path.read_bytes()
    check(sha256(buf).hexdigest() == expected, 'Identity digest mismatch')
    return buf


@dataclass(repr=False)
class Veto:
    """Keys from a single fixed three-market source, never transferable roots."""

    queries: set = field(default_factory=set)
    products: set = field(default_factory=set)
    families: set = field(default_factory=set)
    reserved: set = field(default_factory=set)
    query_keys: set = field(default_factory=set)

    def add(self, queries, pairs):
        self.queries.update(queries)
        for product, family in pairs:
            check(type(product) is str and product, 'Invalid item ID')
            check(type(family) is int and 0 <= family < 1814924, 'Invalid root')
            self.products.add(product)
            self.families.add(family)

    def counts(self):
        return dict(queries=len(self.queries), products=len(self.products),
                    linked_families=len(self.families),
                    reserved_only=len(self.reserved - self.families),
                    veto_families=len(self.families | self.reserved),
                    query_keys=len(self.query_keys))

    def conflicts(self, query=None, key=None, product=None, root=None):
        """Same-snapshot veto reasons. An empty set means unknown, not clean."""
        hits = set()
        if query in self.queries:
            hits.add('query')
        if key in self.query_keys:
            hits.add('query_key')
        if product in self.products:
            hits.add('item')
        if root in self.families or root in self.reserved:
            hits.add('proxy')
        return hits


def add_graph(veto, graph, slate):
    endpoints, items = set(), set()
    for a, b, goods in graph['rows']:
        endpoints.update((a, b))
        items.update(goods)
    check(endpoints == set(slate['excluded']), 'Endpoint drift')
    check(items == graph['family'].keys(), 'Graph products')
    reserved = set(slate['reserved'])
    check(set(graph['family'].values()) <= reserved, 'Unreserved graph')
    check(reserved.isdisjoint(veto.families), 'Reservation overlaps fresh rows')
    check(endpoints.isdisjoint(veto.queries), 'Endpoint reuse')
    veto.add(endpoints, graph['family'].items())
    veto.reserved.update(reserved)


def bank_rows(banks, arrays):
    groups, flags, keep = (arrays[k] for k in ('family', 'flags', 'keep'))
    check(groups.shape == flags.shape == (2, 8192), 'Certificate shape')
    check(keep.shape == (2, 8120) and len(banks) == 2, 'Selection shape')
    retained, other = [], []
    for bank, roots, marks, selected in zip(banks, groups, flags, keep, strict=True):
        check(len(bank) == 1024 and all(len(ids) == 8 for _, ids in bank), 'Bank size')
        check(np.array_equal(selected, np.flatnonzero(marks == 0)[:8120]), 'Bank alignment')
        items = [(q, p) for q, docs in bank for p in docs]
        chosen = set(selected.tolist())
        for i, ((q, p), root) in enumerate(zip(items, roots.tolist(), strict=True)):
            target = retained if i in chosen else other
            target.append((q, p, root))
    return retained, other


def assemble(us, slates, graphs, retained, other):
    veto = Veto()
    for q, key, _, pairs in us:
        check(type(key) is str and len(key) == 64 and key not in veto.query_keys, 'US query key')
        veto.query_keys.add(key)
        veto.add([q], pairs)
    for market in ('es', 'jp'):
        for q, _, pairs in slates[market]['rows']:
            veto.add([q], pairs)
    result = dict(fresh=veto.counts())
    for q, p, g in retained:
        veto.add([q], [(p, g)])
    result['shortcut'] = veto.counts()
    for market in ('es', 'jp'):
        add_graph(veto, graphs[market], slates[market])
    result['with_graph'] = veto.counts()
    for q, p, g in other:
        veto.add([q], [(p, g)])
    result['all'] = veto.counts()
    return veto, result


def rebuild(base):
    old = base / 'L1'
    us = base / 'L2/results' / US
    meta = json.loads(pinned(us / 'receipt.json', PINS[US]))
    check(meta['run'] == US and meta['stage'] == 'L2.37a', 'Run mismatch')
    check(not (us / 'failure.json').exists(), 'Failed inventory')
    done = us / 'done.json'
    check(done.resolve() == done and json.loads(done.read_bytes())['receipt'] == PINS[US], 'Incomplete')
    check(meta['banks'] == PINS[BANKS] and meta['locales'] == PINS[GRAPH], 'Parent mismatch')
    src = {}
    for name in (BANKS, CLOSURE, GRAPH, SLATES):
        receipt = json.loads(pinned(old / name / 'results/fit.json', PINS[name]))
        src[name] = receipt['scores']
        check(src[name]['passed'] and receipt['config']['source'] == meta['source'], 'Source mismatch')
        if name == CLOSURE:
            check(receipt['config']['method'] == meta['deps']['l122_catalog'], 'Closure rule')
            for k in (BANKS, GRAPH, SLATES):
                check(receipt['config']['inputs'][k] == PINS[k], 'Bank provenance')
    check(src[BANKS]['inventory'] == meta['inventory'], 'Bank order')
    banks = json.loads(pinned(old / BANKS / 'data/banks.json', meta['inventory']))['banks']
    certificate = pinned(old / CLOSURE / 'data/certificate.npz', src[CLOSURE]['archive'])
    with np.load(BytesIO(certificate), allow_pickle=False) as arrays:
        kept, others = bank_rows(banks, arrays)
    rows = json.loads(pinned(us / 'identities.json', meta['roster']))
    slates, graphs = {}, {}
    for loc in ('es', 'jp'):
        g = pinned(old / GRAPH / f'data/{loc}.json', src[GRAPH]['hashes'][loc])
        s = pinned(old / SLATES / f'data/{loc}-identity.json', src[SLATES]['identity'][loc])
        graphs[loc], slates[loc] = json.loads(g), json.loads(s)
    return assemble(rows, slates, graphs, kept, others)


if __name__ == '__main__':
    print(json.dumps(rebuild(Path.home() / 'Working/LibEvoke')[1], sort_keys=True))
