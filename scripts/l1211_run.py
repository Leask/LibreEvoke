"""Freeze one question and two private supports per side of a joint target."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l14_data import raw
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l1200_locales import LOCALES
from l13_data import GAINS
from l1202_crosscodes import direction
from l1202_run import BASE, PARENT, encode
from l1206_run import load as archive
from l1211_separate import CHUNK, evaluate

ROSTER = Path('../privatepairs-v1210')
SHA = '7a9e9a638877d674c88c51c9feb7926a8263cc18ce2204572a4c89dee7832d09'


def config():
    files = ['l1-211-separate.md', 'l1211_separate.py', 'l1211_run.py', 'test_l1211.py']
    check(digest(ROSTER / 'results/fit.json') == SHA, 'Roster')
    check(digest(BASE / 'results/fit.json') == PARENT, 'Source')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={BASE.name: PARENT, ROSTER.name: SHA}, model=SPEC['sha256'], chunk=CHUNK)


def load(loc, paths, small):
    src, _ = archive(BASE, loc)
    roster, _ = archive(ROSTER, loc)
    size = CHUNK if small else len(roster['selected'])
    rows = roster['selected'][:size]
    target = direction([row[:4] for row in rows], {(q, d): y for q, d, y in src['grades']})
    grades = {(q, d): GAINS[y] for q, d, y in roster['grades']}
    labels = []
    for row in rows:
        for side, q in enumerate(row[:2]):
            a, b, c, d = row[4 + side * 4:8 + side * 4]
            labels.append([grades[q, a] - grades[q, b], grades[q, c] - grades[q, d]])
    labels = np.sign(labels).astype(np.int32)
    clean = np.array(roster['clean'][:size], dtype=bool)
    qs = [q for r in rows for q in r[:2]]
    ds = [d for r in rows for d in r[2:]]
    check(len(set(qs)) == len(qs) and len(set(ds)) == len(ds), 'Duplicates')
    where = [('product_locale', '=', loc)]
    tab = pq.read_table(paths[0], columns=['query_id', 'query'], use_threads=False,
                        filters=where + [('split', '=', 'train'), ('query_id', 'in', qs)])
    queries = dict(zip(*tab.to_pydict().values(), strict=True))
    tab = pq.read_table(paths[1], columns=['product_id', 'product_title'], use_threads=False,
                        filters=where + [('product_id', 'in', ds)])
    titles = dict(zip(*tab.to_pydict().values(), strict=True))
    check(len(tab) == len(ds), 'Product map')
    return [queries[q] for q in qs], [titles[d][:500] for d in ds], target, labels, clean


@torch.inference_mode()
def run(small):
    idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = raw('examples'), raw('products')
    idle()
    model, tokenizer = load_model()
    start, history, hashes = {}, {}, {}
    for loc in LOCALES:
        questions, docs, target, labels, clean = load(loc, inputs, small)
        batches = []
        for i in range(0, len(target), CHUNK):
            a, b = 2 * i, 2 * (i + CHUNK)
            qi, qw = encode(questions[a:b], 'query', model, tokenizer)
            di, dw = encode(docs[5 * a:5 * b], 'document', model, tokenizer)
            item = dict(qi=qi, qw=qw, di=di, dw=dw,
                        target=target[i:i + CHUNK], labels=labels[a:b], clean=clean[i:i + CHUNK])
            if i == 0:
                _, first = evaluate(item)
                start[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in {**item, **first}.items()}
                if not small:
                    check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Prefix')
            batches.append(item)
        data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        info, saved = evaluate(data)
        history[loc] = info
        print(loc, info['n'], info['scores'], info['passed'], flush=True)
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **data, **saved)
            hashes[loc] = digest(path)
    return dict(start=start, history=history, hashes=hashes,
                passed=all(v['passed'] for v in history.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    target = OUT / (mode + '.json')
    check(not target.exists(), 'Existing inventory')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Pilot drift')
        bind(OUT / 'lock.json', setup)
    bind(target, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
