"""Student-side input identity before training. No model or text artifacts."""

from array import array
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import sys

from l3_supply import require


CONTENT = 509
ROLES = {'query': 256000, 'document': 256001}
VIEWS = ('student', 'chars_then_student')


def payload(ids, role):
    tokens = array('I', [2, ROLES[role]])
    require(tokens.itemsize == 4 and sys.byteorder == 'little', 'Token representation')
    tokens.extend(ids[:CONTENT])
    tokens.append(1)
    return tokens.tobytes()


def raw_inputs(tok, texts):
    # The high-level tokenizer can leave settings on the shared Rust backend.
    tokenizer = tok.backend_tokenizer
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return [x.ids for x in tokenizer.encode_batch(texts, add_special_tokens=False)]


def witness(tok, texts, role, raw):
    """Reproduce l2_sw_encode.marked on CPU, including mask and role slot."""
    import torch

    require(len(texts) <= 16 and len(texts) == len(raw), 'Batch')
    batch = tok(texts, padding=True, truncation=True, max_length=511, return_tensors='pt')
    require(set(batch.keys()) == {'input_ids', 'attention_mask'}, 'Fields')
    for k, x in list(batch.items()):
        code = ROLES[role] if k == 'input_ids' else 1
        batch[k] = torch.cat([x[:, :1], torch.full_like(x[:, :1], code), x[:, 1:]], dim=1)
    require(batch.input_ids.numel() <= 8192, 'Batch limit')
    for ids, mask, source in zip(batch.input_ids.tolist(), batch.attention_mask.tolist(), raw, strict=True):
        n = min(CONTENT, len(source)) + 3
        require(mask == [1] * n + [0] * (len(ids) - n), 'Mask')
        require(ids[n:] == [tok.pad_token_id] * (len(ids) - n), 'Padding')
        require(array('I', ids[:n]).tobytes() == payload(source, role), 'Wrong token sequence')


def dual(tok, texts, role, verify=False):
    """Reuse a common tokenization only when the raw input is identical."""
    primary = raw_inputs(tok, texts)
    changed = [i for i, s in enumerate(texts) if len(s) > 768]
    short = [texts[i][:768] for i in changed]
    clipped = list(primary)
    if changed:
        for i, row in zip(changed, raw_inputs(tok, short), strict=True):
            clipped[i] = row
    if verify:
        witness(tok, texts, role, primary)
        witness(tok, [s[:768] for s in texts], role, clipped)
    return primary, clipped


class Identity:
    """Only store fingerprints and numeric positions, not token streams."""

    def __init__(self):
        self.first = {}
        self.counts = Counter()
        self.same = {}
        self.last = -1

    def add(self, pos, data, length):
        require(pos > self.last and length >= 0, 'Position order or token count')
        self.last = pos
        key = hashlib.sha256(data).digest()
        other = self.first.setdefault(key, pos)
        if pos != other:
            self.same[pos] = other
        self.counts['records'] += 1
        self.counts['truncated'] += int(length > CONTENT)
        self.counts['raw_tokens'] += length
        self.counts['lost_tokens'] += max(0, length - CONTENT)
        self.counts['empty_content'] += int(length == 0)

    def finish(self):
        require(len(self.first) + len(self.same) == self.counts['records'], 'Identity coverage')
        self.first.clear()
        return {**self.counts, 'duplicates': len(self.same)}


def recheck(same, records):
    """Require byte equality for each non-singleton class after a second pass."""
    seen = set()
    original = {}
    centers = set(same.values())
    for i, data in records:
        require(i not in seen and (i in centers or i in same), 'Replay ordinal')
        seen.add(i)
        if i in centers:
            original[i] = data
        if i in same:
            require(same[i] in original and original[same[i]] == data, 'False match')
    require(seen == centers | same.keys(), 'Incomplete replay')


def severity(lo, hi):
    if lo < hi:
        yield 'unequal'
        if lo == 0 and hi >= 2:
            yield 'coarse'
        if lo == 2 and hi == 3:
            yield 'fine'


def relations(rows, lookup, same, roots):
    """Separate direct same-topic collisions from broader component ties."""
    result = {k: Counter() for k in ('unequal', 'coarse', 'fine')}
    groups = defaultdict(set)
    for q, judgments in enumerate(rows.values()):
        counts = Counter(judgments.values())
        require(counts and set(counts) <= {0, 1, 2, 3}, 'Judgment')
        for x, y in combinations(sorted(counts), 2):
            for kind in severity(x, y):
                result[kind]['pairs'] += counts[x] * counts[y]
        subset = defaultdict(list)
        for p, grade in judgments.items():
            i = lookup[p]
            center = same.get(i, i)
            require(len(rows) <= center <= i < len(roots) and center not in same, 'Document ID')
            subset[center].append(grade)
        hit = set()
        for values in subset.values():
            if len(values) > 1:
                for lo, hi in combinations(sorted(values), 2):
                    for k in severity(lo, hi):
                        result[k]['equal_inputs'] += 1
                        hit.add(k)
        for k in hit:
            groups[k].add(roots[q])
            result[k]['affected_queries'] += 1
    keys = ('pairs', 'equal_inputs', 'affected_queries')
    return {k: dict(components=len(groups[k]), **{f: counts[f] for f in keys})
            for k, counts in result.items()}


def merge(roots, same):
    """Combine with existing isolation; never replace links from earlier stages."""
    joins = 0

    def representative(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for i, j in same.items():
        require(0 <= j < i < len(roots) and j not in same, 'Noncanonical edge')
        left, right = representative(i), representative(j)
        if left != right:
            roots[max(left, right)] = min(left, right)
            joins += 1
    for i in range(len(roots)):
        roots[i] = representative(i)
    return joins
