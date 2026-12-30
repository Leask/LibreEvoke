"""Read-only checks after the TRAIN census exits. Do not repeat tokenization.

The producer verifies the private token matches in memory. We can audit
the counts, partitions and provenance, not reconstruct individual matches
from aggregates. The caller checks termination, writer locks and log digest.
"""

from collections import Counter
import json
import math

from l3_isolation import load_roots
from l3_supply import require
from l3_supply_run import ROOT, encode, sha
from l3_t2_text import source
from l3_visibility import CONTENT, VIEWS
from l3_visibility_pilot import checked, package, receipt, student_pins
from l3_visibility_run import PILOT, ancestors


PIN = 'f5b7fe5d423eea90f3d3d688f6f8e7b09f56c05c4f0ba8e2e78da3f58132ad8a'
KINDS = ('unequal', 'coarse', 'fine')


def count(n):
    return type(n) is int and n >= 0


def audit_role(role, n):
    changed, replay = role['changed'], role['replay']
    require(count(changed['limited']) and count(changed['raw'])
            and changed['limited'] <= changed['raw'] <= n, 'Changed sequence')
    require(set(role['stats']) == set(replay['comparisons']) == set(VIEWS), 'Views')
    low, high = 0, 0
    for name in VIEWS:
        a = role['stats'][name]
        require(all(map(count, a.values())) and a['records'] == n, 'Record totals')
        t, lost = a['truncated'], a['lost_tokens']
        filled = n - a['empty_content']
        kept = a['raw_tokens'] - lost
        require(0 <= t <= filled and t <= lost and bool(t) == bool(lost)
                and filled + (CONTENT - 1) * t <= kept <= CONTENT * filled, 'Token totals')
        raw, cut = a['raw_duplicates'], a['duplicates']
        require(raw <= cut < n and cut - raw <= t and max(0, n - filled - 1) <= raw,
                'Identity totals')
        require(replay['comparisons'][name] == [raw, cut], 'Missing replay')
        # Raw duplicate classes are nested inside the cut classes.
        low = max(low, cut + int(cut > 0))
        high += 2 * cut
    require(count(replay['rows']) and low <= replay['rows'] <= min(n, high), 'Replay members')


def audit_groups(data, old, new, n):
    require(len(old) == len(new) and 0 < n < len(old), 'Partition length')
    for a in (old, new):
        require(all(0 <= j <= i and a[j] == j for i, j in enumerate(a)), 'Noncanonical root')
    require(all(new[i] == new[j] for i, j in enumerate(old)), 'Prior split')

    def size(roots):
        return (sum(i == r for i, r in enumerate(roots)),
                sum(i == r for i, r in enumerate(roots[:n])))

    steps = data['groups']
    expected = size(new)
    start = size(old)
    require(start == (steps['before']['all_roots'], steps['before']['query_groups']), 'Old roots')
    a, b = VIEWS
    for sequence in (((a, a), (b, 'both')), ((b, b), (a, 'reverse'))):
        prev = start
        for view, key in sequence:
            state = steps[key]
            require(all(map(count, state.values())), 'Union counts')
            for role in ('query', 'document'):
                require(state[role + '_links'] <= data[role]['stats'][view]['duplicates'], 'Link count')
            current = state['all_roots'], state['query_groups']
            delta = state['query_links'] + state['document_links']
            require(prev[0] - current[0] == delta and state['query_links'] <= prev[1] - current[1] <= delta
                    and 1 <= current[1] <= current[0], 'Union accounting')
            prev = current
        require(prev == expected, 'Final roots')
    return start[1] - expected[1]


def judgments(rows, roots):
    """Count ordered grade opportunities independently of the collision code."""
    pairs = dict.fromkeys(KINDS, 0)
    groups = {k: Counter() for k in KINDS}
    for i, row in enumerate(rows.values()):
        g = [0] * 4
        for grade in row.values():
            require(type(grade) is int and 0 <= grade <= 3, 'Grade')
            g[grade] += 1
        unequal = (len(row)**2 - sum(x * x for x in g)) // 2
        for key, m in zip(KINDS, (unequal, g[0] * (g[2] + g[3]), g[2] * g[3]), strict=True):
            pairs[key] += m
            if m:
                groups[key][roots[i]] += 1
    return {k: dict(pairs=pairs[k], queries=sum(c.values()), groups=len(c), largest=max(c.values(), default=0))
            for k, c in groups.items()}


def triple(x):
    p, q, g = x['pairs'], x['queries'], x['groups']
    require(all(map(count, (p, q, g))) and p >= q >= g and bool(p) == bool(g), 'Pair coverage')
    return p, q, g


def combined(x, y, z):
    a, b, c = triple(x), triple(y), triple(z)
    require(a[0] + b[0] == c[0], 'Pair union')
    for i in (1, 2):
        require(max(a[i], b[i]) <= c[i] <= a[i] + b[i], 'Query or group union')


def audit_contrasts(summary, totals):
    require(set(totals) == set(KINDS), 'Contrasts')
    for k, ref in totals.items():
        require(summary['eligible'][k] == ref['queries'], 'Eligible queries')
        outcomes = summary['effects'][k]
        for side, view in zip(('native', 'clipped'), VIEWS, strict=True):
            levels = []
            for stage in ('raw', 'limited'):
                rel = summary['relations'][view][stage][k]
                require(rel['pairs'] == ref['pairs'], 'Strict denominator')
                levels.append(dict(pairs=rel['equal_inputs'], queries=rel['affected_queries'],
                                   groups=rel['components']))
            raw, cut = levels
            require(triple(outcomes[side + '_prior']) == triple(raw), 'Prior identity')
            require(all(a <= b for a, b in zip(triple(cut), triple(ref), strict=True)), 'Coverage')
            combined(raw, outcomes[side + '_new'], cut)
            combined(outcomes[side + '_only'], outcomes['both'], cut)
        if k != 'unequal':
            gate = outcomes['native_new']['queries'] * 200 >= ref['queries']
            require(ref['queries'] > 0 and summary['at_least_half_percent'][k] is gate, 'Decision rule')

    all_strict, coarse, fine = (summary['effects'][k] for k in KINDS)
    for field in all_strict:
        a, b, c = (triple(part[field]) for part in (all_strict, coarse, fine))
        require(a[0] >= b[0] + c[0] and a[1] >= max(b[1], c[1]) and a[2] >= max(b[2], c[2]),
                'Disjoint contrasts')


def verify(digest):
    folder = ROOT / 'results/f3001'
    require({p.name for p in folder.iterdir()} == {'lock.json', 'receipt.json', 'done.json', 'roots.bin'},
            'Outputs')
    result = receipt(folder, digest)
    lock = json.loads(checked(folder / 'lock.json'))
    require(set(lock) == {'stage', 'run', 'start', 'cpu', 'pid', 'python', 'offline', 'clearml_tcp',
                          'code', 'package', 'parent'}, 'Lock fields')
    require(result['stage'] == 'L3.0f' and result['run'] == 'f3001' and result['cpu'] == [15]
            and result['offline'] is True and result['parent'] == PILOT, 'Run')
    require(0 < result['maxrss_kib'] <= 6 * 1024**2 and 0 < result['cpu_seconds'] < 9600
            and 0 < result['elapsed'] < 10800, 'Resources')
    code = package(ROOT / 'code/f3001')
    require(code == result['code'] and sha(encode(code)) == result['package'] == PIN, 'Code')
    pilot, graph = ancestors(code)
    student_pins()
    require(result['versions'] == pilot['versions'] and result['code_revision'] == pilot['revision']
            and result['parent_roots'] == pilot['sample']['roots'] and result['order'] == graph['order']
            and result['input_sha256'] == graph['input_sha256'], 'Ancestry')
    rows, _ = source()
    n, m = len(rows), graph['corpus']['count']
    require((n, m, sum(map(len, rows.values()))) == (258042, 2303643, 1613421), 'Cardinality')
    for role, size in (('query', n), ('document', m)):
        audit_role(result[role], size)
    cpu = [result[k][s] for k in ('query', 'document') for s in ('first_cpu', 'second_cpu')]
    require(all(x >= 0 for x in cpu) and math.fsum(cpu) <= result['cpu_seconds'], 'CPU')
    old = load_roots(ROOT / 'results/i3002/roots.bin', graph['files']['roots'], n + m)
    new = load_roots(folder / 'roots.bin', result['roots'], n + m)
    delta = audit_groups(result, old, new, n)
    totals = judgments(rows, new)
    audit_contrasts(result['contrasts'], totals)
    require(receipt(folder, digest) == result, 'Changed receipt')
    return dict(added_query_merges=delta, denominators=totals)
