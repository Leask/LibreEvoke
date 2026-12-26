"""Exact query overlap with published English training data. No test access."""

from __future__ import annotations

import argparse
from pathlib import Path
import unicodedata

from l1_delta import original_data
from l1_encode import digest, write_json
from l1_rank import DOMAINS, OLD, panels, require
from l1_review import checked_ranks, extract


REPO = 'lightonai/embeddings-fine-tuning-filtered-en'
REVISION = '3464b0de66da5834f165a7eded49f1cc63d0b5eb'
FILES = {
    'fever': (109735, '781faa9b2e8681321d5fef34e439c97fc2c71038357f973824bae3ba7cd7bc06'),
    'fiqa': (5365, '0660920d3ce356573f29c1a438214d8cc88cc516b2bf44ca904f3d68a7c2cb87'),
    'hotpotqa': (83982, '9907d25bfbd2dd5fbdb759116ebebd6f28794b61acb0d51f441710cb0d74fbe6'),
    'nq': (114030, '5ea1af12026243478627108a6644c1a50a5ca2d4bede3c27f3a4413a4f3e36bc'),
}


def canonical(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def matches(texts, public):
    normalized = {canonical(s) for s in public}
    exact = sum(s in public for s in texts)
    relaxed = sum(canonical(s) in normalized for s in texts)
    return dict(total=len(texts), exact=exact, normalized_only=relaxed - exact,
                unmatched=len(texts) - relaxed)


def summarize(series, positions):
    if not positions:
        return dict(n=0)
    return dict(n=len(positions), metrics={
        key: {m: sum(rows[i][m] for i in positions) / len(positions)
              for m in ('ndcg10', 'recall100')}
        for key, rows in series.items()
    })


def diagnostics(args, qs, fit, val, exposed):
    root = args.evaluation
    if args.view == 'original':
        _, ranks = checked_ranks(root / 'dense', qs, fit, val)
    else:
        ranks = extract(args.input / OLD / 'baseline-rank/rankings.jsonl',
                        ['dense', 'bm25'], qs, val)
        ranks['B'] = extract(args.input / OLD / 'rank-B-compact/rankings.jsonl',
                             ['hybrid'], qs, val)['hybrid']
    for model in ('sparseup', 'slideon'):
        _, records = checked_ranks(root / model / 'compact', qs, fit, val)
        for route in ('semantic', 'fixed'):
            ranks[model + '-' + route] = records[route]
    result = {}
    for domain in ['pooled', *DOMAINS]:
        panel = [j for j, i in enumerate(val)
                 if domain == 'pooled' or qs[i]['subset'] == domain]
        result[domain] = {
            label: summarize(ranks, [j for j in panel if (val[j] in exposed) == flag])
            for label, flag in [('exact', True), ('other', False)]
        }
    return result


def audit(args):
    import pyarrow.parquet as pq

    questions, fit, val = panels(args.input)
    changes = original_data(args.original)['query']
    full = [changes.get(i, row['query']) for i, row in enumerate(questions)]
    parts = dict(train=[i for i, r in enumerate(questions) if r['split'] == 'fit'],
                 calibration=fit, validation=val)
    report = dict(repository=REPO, revision=REVISION, source=digest(Path(__file__)),
                  locked_test=False, files=FILES, counts={})
    exposed = set()
    for domain in DOMAINS:
        path = args.public / (domain + '_en-00000-of-00001.parquet')
        size, sha = FILES[domain]
        require(digest(path) == sha, 'public training data changed')
        column = pq.read_table(path, columns=['query'], use_threads=False)['query']
        require(len(column) == size and not column.null_count, 'incomplete questions')
        known = set(column.to_pylist())
        exposed.update(i for i in val
                       if questions[i]['subset'] == domain and full[i] in known)
        report['counts'][domain] = {
            key: matches([full[i] for i in ids if questions[i]['subset'] == domain], known)
            for key, ids in parts.items()
        }
    if args.view:
        report['view'] = args.view
        report['compact'] = diagnostics(args, questions, fit, val, exposed)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('input', 'original', 'public', 'report'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--view', choices=('prefix', 'original'))
    parser.add_argument('--evaluation', type=Path)
    args = parser.parse_args()
    require(bool(args.view) == bool(args.evaluation), 'need both view and evaluation')
    require(not args.report.exists(), 'new receipt only')
    write_json(args.report, audit(args))
