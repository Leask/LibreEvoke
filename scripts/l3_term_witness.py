"""Sufficiency of individual lexical signs, not a retrieval score."""

from collections import Counter
from itertools import product
from statistics import median

from l3_supply import require


def sign(a, b, la, lb):
    """Bit flags: binary-only, robust at both endpoints, possible at either."""
    if not a:
        return 0
    if not b:
        return 7
    raw, relative = a > b, a * lb > b * la
    return 2 * (raw and relative) + 4 * (raw or relative)


def evidence(keys, high, win, lose):
    """Return low/high support masks for the preferred and reverse orders."""
    a, la = win
    b, lb = lose
    pos, neg = [0, 0], [0, 0]
    for term in keys:
        k = int(term in high)
        pos[k] |= sign(a[term], b[term], la, lb)
        neg[k] |= sign(b[term], a[term], lb, la)
    return pos, neg


def indicators(low, high):
    row = {}
    for field, bit in [('binary', 1), ('robust', 2), ('possible', 4)]:
        code = ('L' if low & bit else '') + ('H' if high & bit else '')
        for group in ('none', 'L', 'H', 'LH'):
            row[field + '_' + group] = int(group == (code or 'none'))
    row['exclusive'] = int(bool(high & 2) and not low & 4)
    return row


def compare(examples, documents, high, upper, lower):
    macro, reached = Counter(), Counter()
    count = pairs = 0
    for real, placebo, grades in examples:
        wins = [p for p in grades if grades[p] in upper]
        losses = [p for p in grades if grades[p] in lower]
        n = len(wins) * len(losses)
        if not n:
            continue
        count += 1
        pairs += n
        topic = Counter()
        for a, b in product(wins, losses):
            for arm, keys in [('real', real), ('placebo', placebo)]:
                masks = evidence(keys, high, documents[a], documents[b])
                for side, mask in zip(('forward', 'reverse'), masks, strict=True):
                    for metric, value in indicators(*mask).items():
                        topic[arm, side, metric] += value
        for field, value in topic.items():
            macro[field] += value / n
            reached[field] += int(value > 0)
    require(count > 0, 'No eligible topics')
    result = dict(n=count, pairs=pairs)
    for side in ('forward', 'reverse'):
        block = {}
        for arm, direction, metric in macro:
            if arm != 'real' or direction != side:
                continue
            a, b = macro[arm, side, metric] / count, macro['placebo', side, metric] / count
            block[metric] = dict(real=a, placebo=b, difference=a-b,
                                 real_n=reached[arm, side, metric],
                                 placebo_n=reached['placebo', side, metric])
        for arm in ('real', 'placebo'):
            for field in ('binary', 'robust', 'possible'):
                total = sum(v[arm] for k, v in block.items() if k.startswith(field + '_'))
                require(abs(total - 1.) < 1.e-10, 'Presence partition')
            require(block['exclusive'][arm] <= block['robust_H'][arm], 'Exclusive containment')
        result[side] = block
    return result


def report(examples, documents, df, n):
    result = {}
    for name, upper, lower in [('coarse', {2, 3}, {0}), ('fine', {3}, {2})]:
        arm = {}
        for pct in (10, 50):
            high = {key for key, size in df.items() if size * 100 >= pct * n}
            arm[str(pct)] = compare(examples, documents, high, upper, lower)
        focus = arm['10']['forward']['exclusive']
        arm['flag'] = focus['real'] >= .01 and focus['difference'] > 0
        result[name] = arm
    return result


def costs(examples, df, n):
    """Rebuild w3001 from query positions, not the original work function."""
    usage = Counter()
    lengths = []
    for row, _, _ in examples:
        load = 0
        for term in row:
            usage[term] += df[term]
            load += df[term]
        lengths.append(load)
    total = sum(lengths)
    require(total > 0 and total == sum(usage.values()), 'Cost sum')
    order = usage.most_common()
    cut = (len(order) + 99) // 100

    def subtotal(items):
        cost = sum(mass for _, mass in items)
        return dict(keys=len(items), work=cost, fraction=cost / total)

    heavy = {str(p): subtotal([(k, v) for k, v in order if df[k] * 100 >= n * p])
             for p in (1, 10, 50)}
    return dict(n=len(lengths), present=sum(c > 0 for c in usage.values()), requested=len(order),
                zero=lengths.count(0), mean=total / len(lengths), median=median(lengths),
                p95=sorted(lengths, reverse=True)[len(lengths) // 20],
                total=total, heavy=heavy, head=subtotal(order[:cut]))
