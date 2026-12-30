"""How much training evidence disappears *because* of the input limit?"""

from collections import Counter, defaultdict
from itertools import combinations

from l3_supply import require
from l3_visibility import severity


def check_nested(raw, limited):
    """Truncating identical sequences cannot split an actual equivalence class."""
    for i, j in raw.items():
        require(j < i and j not in raw and limited.get(i, i) == limited.get(j, j), 'Split token class')


def collisions(row, positions, same):
    """Return only strict comparisons inside a direct identity class on this query."""
    groups = defaultdict(list)
    for pid, grade in row.items():
        i = positions[pid]
        groups[same.get(i, i)].append((grade, i))
    for items in groups.values():
        if len(items) >= 2:
            for (lo, i), (hi, j) in combinations(sorted(items), 2):
                if lo != hi:
                    yield lo, hi, i, j


def effects(rows, positions, native, clipped, roots):
    """Each input tuple is (unlimited classes, classes at the actual token limit).

    Count teacher-character control gains and losses both ways: a character
    cutoff can affect subword boundaries inside the retained prefix.
    """
    for raw, limit in (native, clipped):
        check_nested(raw, limit)
    _, a = native
    _, b = clipped
    records = {key: Counter() for key in ('unequal', 'coarse', 'fine')}
    topics, components = Counter(), defaultdict(set)
    for q, row in enumerate(rows.values()):
        affected = set()
        for name, (raw, limited), other in (('native', native, b), ('clipped', clipped, a)):
            for lo, hi, i, j in collisions(row, positions, limited):
                origin = 'prior' if raw.get(i, i) == raw.get(j, j) else 'new'
                unique = other.get(i, i) != other.get(j, j)
                for kind in severity(lo, hi):
                    for outcome in (name + '_' + origin, name + '_only' if unique else 'both'):
                        if outcome == 'both' and name == 'clipped':
                            continue
                        records[kind][outcome] += 1
                        affected.add((kind, outcome))
        for key in affected:
            topics[key] += 1
            components[key].add(roots[q])
    fields = ('native_prior', 'native_new', 'clipped_prior', 'clipped_new',
              'native_only', 'clipped_only', 'both')
    return {key: {f: dict(pairs=c[f], queries=topics[key, f], groups=len(components[key, f]))
                  for f in fields} for key, c in records.items()}


def reconcile(result, raw, limited, control_raw, control_limited):
    """Require aggregate agreement with separately counted direct relations."""
    for k, numbers in result.items():
        require(raw[k]['pairs'] == limited[k]['pairs'] == control_raw[k]['pairs']
                == control_limited[k]['pairs'], 'Changed denominator')
        for view, before, after in (('native', raw, limited), ('clipped', control_raw, control_limited)):
            prior = numbers[view + '_prior']
            require(prior['pairs'] == before[k]['equal_inputs']
                    and prior['queries'] == before[k]['affected_queries']
                    and prior['groups'] == before[k]['components'], 'Prior totals')
            require(prior['pairs'] + numbers[view + '_new']['pairs']
                    == after[k]['equal_inputs']
                    == numbers[view + '_only']['pairs'] + numbers['both']['pairs'], 'Limit totals')
