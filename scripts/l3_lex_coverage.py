"""Evidence observability for TRAIN queries, without ranking or gradients."""

from collections import Counter
import ctypes as ct
import fcntl
import json
import os
from pathlib import Path
import re
import resource
import socket
import sys
import time

import regex

from l3_supply import norm, require
from l3_supply_run import ROOT, encode, save, sha
from l3_t2_supply import FILES, body, validate
from l3_t2_text import COLLECTION, stream


CODE = Path(__file__).resolve().parent
PARENT = 'ed4f195df32603a5aa9dd4270108c446a75020ed7eed757467b4486ad860bb1f'
WORD = regex.compile(r'[\p{L}\p{N}_][\p{L}\p{N}\p{M}_\u200c\u200d]*')
ARMS = ('RR', 'PI', 'II')


def prior(text):
    return set(WORD.findall(norm(text)))


class Probe:
    def __init__(self, path):
        self.fun = ct.CDLL(str(path)).libre_probe
        self.fun.restype = ct.c_int
        self.fun.argtypes = [ct.c_char_p, ct.c_int, ct.POINTER(ct.c_char), ct.c_size_t]

    def __call__(self, text, parsed=False):
        require('\0' not in text, 'Embedded NUL')
        raw = text.encode()
        dst = ct.create_string_buffer(16 * len(raw) + 128)
        length = self.fun(raw, int(parsed), dst, len(dst))
        if parsed and length == -1:
            return None
        require(0 <= length <= len(dst), 'Tokenization')
        if not length:
            return set()
        data = dst.raw[:length]
        require(data[-1] == 0, 'Unterminated key')
        return set(data[:-1].decode().split('\0'))


def select(path, n):
    texts = {}
    with path.open(encoding='utf8') as f:
        for line in body(f, 'qid\ttext'):
            qid, text = line.rstrip('\r\n').split('\t', 1)
            texts[qid] = text
    order = sorted(texts, key=lambda q: sha(('L3.0v/' + norm(texts[q])).encode()))
    require(len(order) == 258042 and n <= len(order), 'TRAIN count')
    return {q: texts[q] for q in order[:n]}


def load(n):
    parent = ROOT / 'results/u3001'
    receipt = (parent / 'receipt.json').read_bytes()
    require(sha(receipt) == PARENT == json.loads((parent / 'done.json').read_bytes())['sha256'], 'Parent')
    require(json.loads(receipt)['ready_for_overlap'] and not (parent / 'failure.json').exists(), 'Gate')
    cache = ROOT / 'cache/t2'
    paths = {}
    for name, (size, oid) in FILES.items():
        path = cache / oid
        validate(path.read_bytes(), size, oid)
        paths[name] = path
    qs = select(paths['queries.train.tsv'], n)
    labels = {q: {} for q in qs}
    with paths['qrels.train.tsv'].open(encoding='utf8') as f:
        for line in body(f, 'qid\t-\tpid\trel'):
            q, _, p, g = line.split()
            if q in labels:
                require(p not in labels[q], 'Duplicate')
                labels[q][p] = int(g)
    wanted = {p for row in labels.values() for p in row}
    docs = {}
    path = cache / COLLECTION
    with path.open('rb') as f:
        stream(f)
        f.seek(0)
        require(next(f).rstrip(b'\r\n') == b'pid\ttext', 'Header')
        for line in f:
            k, text = line.split(b'\t', 1)
            p = k.decode()
            if p in wanted:
                docs[p] = text.rstrip(b'\r\n').decode()
    require(set(docs) == wanted and all(labels.values()), 'Coverage')
    return qs, docs, labels


def observe(qs, docs, labels, probe):
    tokens = {q: (prior(t), probe(t, True), probe(t)) for q, t in qs.items()}
    doc = {p: (prior(t), probe(t)) for p, t in docs.items()}
    order = list(qs)
    usable = [(q, w) for q, w in zip(order, order[1:] + order[:1], strict=True)
              if tokens[q][1] and tokens[w][1]]
    require(all(norm(qs[q]) != norm(qs[w]) for q, w in usable), 'Control collision')
    grade_topics = Counter()
    results = {}
    for arm in ARMS:
        results[arm] = dict(query_keys=0, different_from_ii=0, hit=0, placebo=0,
                            grades=[0.] * 4, placebo_grades=[0.] * 4, wins=0, losses=0)
    pos = 0
    for q, w in usable:
        groups = [[p for p, val in labels[q].items() if val == g] for g in range(4)]
        grade_topics.update(g for g, ids in enumerate(groups) if ids)
        pos += int(bool(groups[2] or groups[3]))
        for j, arm in enumerate(ARMS):
            s = results[arm]
            s['query_keys'] += len(tokens[q][j])
            s['different_from_ii'] += int(tokens[q][j] != tokens[q][2])
            for target, field, series in [(q, 'hit', 'grades'), (w, 'placebo', 'placebo_grades')]:
                keys = tokens[target][j]
                hits = [sum(not keys.isdisjoint(doc[p][min(j, 1)]) for p in ids) for ids in groups]
                if hits[2] or hits[3]:
                    s[field] += 1
                for g, ids in enumerate(groups):
                    if ids:
                        s[series][g] += hits[g] / len(ids)
            first = any(not tokens[q][j].isdisjoint(doc[p][min(j, 1)]) for p in groups[2] + groups[3])
            second = any(not tokens[q][2].isdisjoint(doc[p][1]) for p in groups[2] + groups[3])
            s['wins'] += int(second and not first)
            s['losses'] += int(first and not second)
    ref = results['II']['hit']
    for x in results.values():
        require(x['wins'] - x['losses'] == ref - x['hit'], 'Paired identity')
        for field in ('grades', 'placebo_grades'):
            x[field] = [total / grade_topics[g] if grade_topics[g] else None
                        for g, total in enumerate(x[field])]
    other = max(results['RR']['hit'], results['PI']['hit'], results['II']['placebo'])
    passes = len(usable) * 10 >= 9 * len(qs) and pos >= 512 and 10 * (ref - other) >= pos
    return dict(order=sha(encode(order)), common=len(usable), questions=len(qs), positive=pos,
                all_positive=sum(any(g >= 2 for g in ls.values()) for ls in labels.values()),
                unsupported=sum(not t[1] for t in tokens.values()), grades=dict(grade_topics),
                documents=len(docs), keys={name: sum(len(row[i]) for row in doc.values())
                                          for i, name in enumerate(['regex', 'icu'])},
                results=results, require_symmetric_control=passes)


def audit():
    library = Path(os.environ['L3_PROBE'])
    receipt = json.loads(os.environ['L3_PROBE_BUILD'])
    require(sha(library.read_bytes()) == receipt['library'], 'Library pin')
    probe = Probe(library)
    return dict(parent=PARENT, build=receipt, regex=regex.__version__, **observe(*load(2048), probe))


def main(run, expected):
    require(re.fullmatch('v3[0-9]{3}', run) and CODE == ROOT / 'code' / run, 'Run location')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1' and len(os.sched_getaffinity(0)) == 1, 'CPU')
    hashes = {p.name: sha(p.read_bytes()) for p in CODE.iterdir() if p.is_file()}
    require(len(hashes) == 15 and sha(encode(hashes)) == expected, 'Code pin')
    os.umask(0o077)
    with (ROOT / 'supply.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = ROOT / 'results' / run
        out.mkdir()
        try:
            start = time.time()
            clock = time.monotonic()
            try:
                with socket.create_connection(('100.116.110.26', 8008), timeout=2):
                    clearml_tcp = True
            except OSError:
                clearml_tcp = False
            base = dict(run=run, start=start, stage='L3.0v', package=expected,
                        code=hashes, python=sys.version.split()[0], pid=os.getpid(),
                        cpu=list(os.sched_getaffinity(0)), clearml_tcp=clearml_tcp, offline=True)
            save(out / 'lock.json', base)
            data = audit()
            usage = resource.getrusage(resource.RUSAGE_SELF)
            data.update(base, elapsed=time.monotonic() - clock, maxrss_kib=usage.ru_maxrss,
                        cpu_seconds=usage.ru_utime + usage.ru_stime)
            receipt = save(out / 'receipt.json', data)
            save(out / 'done.json', dict(sha256=receipt))
            print('Done', run, receipt, flush=True)
        except Exception as exc:
            error = dict(failed=time.time(), error=type(exc).__name__,
                         message=str(exc) if type(exc) is ValueError and len(str(exc)) < 32 else '',
                         status=getattr(exc, 'code', None))
            save(out / 'failure.json', error)
            print('Failed', run, error, flush=True)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main(*sys.argv[1:])
