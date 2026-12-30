"""Count distinct human evidence and generator overlap in PolQA TRAIN."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
from itertools import combinations, product
import json
import re
import subprocess
import unicodedata

from l3_supply import require


REV = 'd78d036ef08ab3b9f4d85a2893f4d3a0c95a6f37'
URL = f'https://huggingface.co/datasets/ipipan/polqa/resolve/{REV}/data/train.csv'
SIZE = 56242880
SHA = '628edcc3c023ccff4b68910f77da12152d3de9fb96704a3730c418feaace07ce'
FIELDS = ('question_id passage_title passage_text passage_wiki passage_id '
          'duplicate question relevant annotated_by answers question_formulation '
          'question_type entity_type entity_subtype split passage_source').split()
SOURCE = {'zero-shot': 'Z', 'hard-negatives': 'N', 'human': 'H'}
BOOL = {'False': 0, 'True': 1}
CONTRASTS = ('NZ', 'HN', 'HZ')


def fetch():
    p = subprocess.run([
        'curl', '-q', '--proto', '=https', '--proto-redir', '=https',
        '-fsSL', '--max-time', '90', '--max-filesize', str(SIZE), URL,
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(p.returncode == 0 and len(p.stdout) == SIZE
            and sha256(p.stdout).hexdigest() == SHA, 'TRAIN identity')
    return p.stdout


def rows(data):
    require(len(data) == SIZE and sha256(data).hexdigest() == SHA, 'Wrong input')
    reader = csv.DictReader(StringIO(data.decode(), newline=''))
    require(reader.fieldnames == FIELDS, 'Header')
    for row in reader:
        require(len(row) == len(FIELDS) and row['split'] == 'train'
                and row['passage_source'] in SOURCE and row['relevant'] in BOOL
                and row['duplicate'] in BOOL and row['question_id'].isdecimal(), 'Record')
        yield (int(row['question_id']), row['question'], row['passage_id'],
               row['passage_wiki'], row['passage_text'], SOURCE[row['passage_source']],
               BOOL[row['relevant']], BOOL[row['duplicate']])


def normalized(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))


class Graph:
    """Link questions before any eligibility or conflict filtering."""

    def __init__(self):
        self.parent = {}
        self.owner = {}

    def root(self, q):
        while self.parent[q] != q:
            self.parent[q] = self.parent[self.parent[q]]
            q = self.parent[q]
        return q

    def add(self, q, channel, key):
        self.parent.setdefault(q, q)
        if key:
            a = self.root(self.owner.setdefault((channel, key), q))
            b = self.root(q)
            self.parent[max(a, b)] = min(a, b)


def account(records):
    graph = Graph()
    questions = {}
    bodies = {}
    invalid = set()
    edges = defaultdict(set)
    totals, raw, flags, missing, unmatched = (Counter() for _ in range(5))
    for q, question, pid, wiki, text, source, label, flag in records:
        require(questions.setdefault(q, question) == question and normalized(question),
                'Question identity')
        graph.add(q, 'query', normalized(question))
        key = source + str(label)
        totals['rows'] += 1
        raw[key] += 1
        flags[key] += flag
        if not pid:
            missing[key] += 1
            totals['body_without_id'] += int(bool(wiki))
            continue
        require(re.fullmatch(r'\d+-\d+', pid), 'Article and paragraph')
        graph.add(q, 'article', pid.split('-')[0])
        body = normalized(wiki)
        graph.add(q, 'body', body)
        if not body or bodies.setdefault(pid, wiki) != wiki:
            invalid.add(pid)
        if text != wiki:
            unmatched[key] += 1
        totals['mapped_rows'] += 1
        edges[q, pid].add((source, label))
    slates = {q: [] for q in questions}
    breakdown = Counter()
    totals.update(dict(questions=len(questions), mapped_questions=len({q for q, _ in edges}),
                       passages=len(set(bodies) | invalid), invalid=len(invalid),
                       mapped_edges=len(edges), source_edges=sum(map(len, edges.values()))))
    for (q, pid), tags in sorted(edges.items()):
        grades = {label for _, label in tags}
        totals['multiple_sources'] += len({s for s, _ in tags}) > 1
        totals['label_conflicts'] += len(grades) > 1
        if pid in invalid or len(grades) > 1:
            continue
        label = grades.pop()
        sources = ''.join(sorted({s for s, _ in tags}))
        slates[q].append((pid, sources, label))
        breakdown[sources + str(label)] += 1
        totals['usable'] += 1
    roots = {q: graph.root(q) for q in questions}
    meta = dict(counts=dict(totals), raw=dict(raw), flagged=dict(flags),
                unmapped=dict(missing), mismatched=dict(unmatched), usable=dict(breakdown))
    return meta, slates, roots


def options(slate, exclusive):
    buckets = defaultdict(list)
    for pid, sources, label in slate:
        if not exclusive or len(sources) == 1:
            for source in sources:
                buckets[source, label].append(pid)
    return buckets


def enough(buckets, sources, article=True):
    # Hall's condition: all demanded sign/source slots need distinct witnesses.
    pools = [{p.split('-')[0] if article else p for p in buckets.get((s, g), [])}
             for s in sources for g in (0, 1)]
    for size in range(1, len(pools) + 1):
        if any(len(set.union(*part)) < size for part in combinations(pools, size)):
            return False
    return True


def summary(ids, roots, sizes):
    counts = Counter(roots[q] for q in ids)
    mass = len(ids)
    largest = max(counts.values(), default=0)
    return dict(n=mass, groups=len(counts), largest=largest,
                singletons=sum(sizes[roots[q]] == 1 for q in ids),
                effective=mass ** 2 / sum(c * c for c in counts.values()) if mass else 0.,
                rank=sha256(json.dumps(sorted((q, roots[q]) for q in ids)).encode()).hexdigest())


def eligible(slates, roots):
    sizes = Counter(roots.values())
    members = defaultdict(set)
    for q, slate in slates.items():
        for exclusive in (False, True):
            b = options(slate, exclusive)
            for source in (*'HNZ', *CONTRASTS):
                for article in (True, False):
                    if enough(b, source, article):
                        channel = 'exclusive' if exclusive else 'inclusive'
                        kind = 'article' if article else 'passage'
                        members[f'{source}_{channel}_{kind}'].add(q)
    keys = ['_'.join(c) for c in product((*'HNZ', *CONTRASTS),
            ('exclusive', 'inclusive'), ('article', 'passage'))]
    stats = {k: summary(members[k], roots, sizes) for k in keys}
    primary = stats['NZ_exclusive_article']
    adequate = (primary['n'] >= 512 and primary['groups'] >= 256
                and 10 * primary['largest'] <= primary['n'])
    frozen = []
    for s in 'HNZ':
        a = stats[s + '_exclusive_article']
        if a['n'] >= 256 and a['singletons'] >= 128:
            frozen.append(s)
    return dict(complete=summary(slates, roots, sizes), stats=stats,
                mechanism_eligible=adequate, frozen_eligible=frozen)


def bias(slates, high, low):
    """Ignore the text. Only the source of a nomination is observed."""
    wins = losses = ties = 0
    mixed, cross = [], []
    overlap = 0
    for q in sorted(slates):
        b = options(slates[q], True)
        hp, hn, lp, ln = (len(b[s, g]) for s in (high, low) for g in (1, 0))
        good, bad, same = hp * ln, hn * lp, hp * hn + lp * ln
        if not (hp + hn and lp + ln and good + bad):
            continue
        wins += good
        losses += bad
        ties += same
        overlap += int(good > 0 and bad > 0)
        cross.append(good / (good + bad))
        mixed.append((good + .5 * same) / (good + bad + same))
    return dict(top=high, bottom=low, queries=len(mixed), both_directions=overlap,
                wins=wins, losses=losses, ties=ties,
                macro=sum(mixed) / len(mixed) if mixed else None,
                cross_only=sum(cross) / len(cross) if cross else None)


def census(data):
    meta, slates, roots = account(rows(data))
    require(len(roots) == 5000, 'TRAIN count')
    return dict(revision=REV, sha256=SHA, **meta, **eligible(slates, roots),
                source_only=[bias(slates, a, b) for a, b in ('HN', 'HZ', 'ZN')])


if __name__ == '__main__':
    print(json.dumps(census(fetch()), sort_keys=True, allow_nan=False))
