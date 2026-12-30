"""L4.0a: private TRAIN-only WikiQA inventory, never a release dataset."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.request import urlopen


REV = '3f104672b5de699878fe7907afc486f0de325eb5'
SHA = '55e3c86de5f7922f68320e8a7f527a854e6add14f9e5f72b9cca97efcdc915ea'
SIZE = 2004001
URL = (f'https://huggingface.co/datasets/microsoft/wiki_qa/resolve/{REV}/'
       'data/train-00000-of-00001.parquet')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return sha256(value.encode()).hexdigest()


def stable(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      allow_nan=False, separators=(',', ':'))


def normalized(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))


class Groups:
    def __init__(self, names):
        self.parent = {key: key for key in names}
        self.owner = {}
        self.by_term = defaultdict(list)
        self.features = {}

    def root(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a, b):
        x, y = self.root(a), self.root(b)
        self.parent[max(x, y)] = min(x, y)

    def link(self, key, kind, raw, near=False):
        text = normalized(raw) or raw.strip()
        value = (kind, text)
        if value in self.owner:
            self.join(key, self.owner[value])
            return
        self.owner[value] = key
        if not near:
            return
        terms = set(text.split())
        # A shared prefix term must exist at Jaccard >= 4/5. Index every
        # term of earlier rows and probe only enough of this row to prove it.
        limit = len(terms) - (4 * len(terms) + 4) // 5 + 1
        rare = sorted(terms, key=lambda t: (len(self.by_term[kind, t]), t))
        seen = set()
        for term in rare[:limit]:
            for other in self.by_term[kind, term]:
                if other in seen:
                    continue
                seen.add(other)
                prev = self.features[other]
                if 5 * min(len(prev), len(terms)) < 4 * max(len(prev), len(terms)):
                    continue
                if 9 * len(terms & prev) >= 4 * (len(terms) + len(prev)):
                    self.join(key, self.owner[other])
        self.features[value] = terms
        for term in terms:
            self.by_term[kind, term].append(value)


def inventory(rows):
    questions = {}
    for row in rows:
        qid = row['question_id']
        q, title, answer = [row[k].strip() for k in ('question', 'document_title', 'answer')]
        require(qid and q and answer and title and row['label'] in (0, 1), 'bad TRAIN row')
        item = questions.setdefault(qid, (q, title, []))
        require(item[:2] == (q, title), 'inconsistent TRAIN id')
        item[2].append((answer, row['label']))
    groups = Groups(questions)
    corpus, examples = {}, {}
    counts = Counter()
    for key, (question, title, pairs) in questions.items():
        groups.link(key, 'question', question, near=True)
        groups.link(key, 'title', title)
        for sentence, _ in pairs:
            groups.link(key, 'body', sentence)
        marks = {}
        for start in range(0, len(pairs), 2):
            pieces, labels = zip(*pairs[start:start + 2], strict=True)
            text = ' '.join(pieces)
            doc = digest(text)
            require(corpus.setdefault(doc, text) == text, 'collision')
            groups.link(key, 'body', text)
            groups.link(key, 'block', text, near=True)
            counts['blocks'] += 1
            mark = dict(lengths=list(map(len, pieces)), labels=list(labels))
            if marks.setdefault(doc, mark) != mark:
                marks[doc] = None
        counts['conflict_docs'] += sum(m is None for m in marks.values())
        # A conflicting annotation is not an explicit no-answer judgment.
        examples[key] = dict(id=key, query=question,
                             marks={k: m for k, m in marks.items() if m},
                             conflict=any(m is None for m in marks.values()))
    ids = sorted(corpus)
    numbers = {key: i for i, key in enumerate(ids)}
    docs = [corpus[k] for k in ids]
    roots = [groups.root(k) for k in questions]
    folds = {root: int(digest('41001:' + root), 16) % 5 for root in set(roots)}
    doc_groups = [groups.root(groups.owner['block', normalized(t) or t]) for t in docs]
    order = sorted(questions, key=lambda k: digest('41001:' + k))
    selected = defaultdict(list)
    used = set()
    for key in order:
        item = examples[key]
        root = groups.root(key)
        labels = [max(m['labels']) for m in item['marks'].values()]
        positive = 1 in labels
        counts['answerable'] += int(positive)
        counts['graded'] += int(positive and 0 in labels)
        if not positive or root in used:
            continue
        role = 'dev' if folds[root] == 0 else 'train'
        if len(selected[role]) < (96 if role == 'dev' else 144):
            selected[role].append(key)
            used.add(root)
    for key in order:
        item = examples[key]
        root = groups.root(key)
        if (not folds[root] or root in used or item['conflict']
                or any(max(m['labels']) for m in item['marks'].values())):
            continue
        selected['null'].append(key)
        used.add(root)
        if len(selected['null']) == 16:
            break
    counts.update(queries=len(questions), docs=len(docs), groups=len(folds),
                  largest=max(Counter(roots).values()), train_docs=sum(bool(folds[g]) for g in doc_groups))
    panels, audit = {}, {}
    for role in ('train', 'null', 'dev'):
        panel, info = [], Counter()
        for key in selected[role]:
            item = examples[key]
            marks = {str(numbers[k]): v for k, v in item['marks'].items()}
            require(all(doc_groups[int(i)] == groups.root(key) for i in marks), 'group split')
            panel.append(dict(id=key, query=item['query'], group=groups.root(key), marks=marks))
            labels = [m['labels'] for m in marks.values()]
            info['contrast'] += int(any(set(y) == {0, 1} for y in labels))
            info['graded'] += int({max(y) for y in labels} == {0, 1})
        info['n'] = len(panel)
        panels[role] = panel
        audit[role] = dict(info, order=digest(stable(selected[role])))
    return dict(docs=docs, train_mask=[bool(folds[g]) for g in doc_groups],
                **panels), dict(counts=dict(counts), panels=audit, corpus=digest(stable(ids)))


def main(out):
    sys.path.insert(0, str(Path.home() / 'Working/LibEvoke/L1/cache/exposure-deps'))
    import pyarrow
    import pyarrow.parquet as pq

    with urlopen(URL, timeout=30) as stream:
        raw = stream.read(SIZE + 1)
    require(len(raw) == SIZE and sha256(raw).hexdigest() == SHA, 'TRAIN pin')
    src = out / 'wikiqa.train.parquet'
    src.write_bytes(raw)
    data, audit = inventory(pq.read_table(src, use_threads=False).to_pylist())
    print(stable(dict(revision=REV, sha=SHA, arrow=pyarrow.__version__, **audit)), flush=True)
    require([len(data[k]) for k in ('train', 'dev', 'null')] == [144, 96, 16], 'supply')
    for key, values in data.items():
        with (out / f'{key}.json').open('x') as stream:
            stream.write(stable(values))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
