"""Frozen bilingual source-to-target reversal diagnostics."""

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
from l1202_crosscodes import SIZE, direction
from l1202_run import BASE, PARENT, encode
from l1206_run import load as archive
from l1206_run import BASE as CATALOG
from l1207_pairedstep import ARMS, CHUNK, evaluate, ranks

ROSTER = Path('../witnesspack-v1206')
SHA = '07d9de007ddee860a665083e84622fbc80553d8de750f4fdcd5b7b0b7a521118'


def config():
    files = ['l1-207-pairedstep.md', 'l1207_pairedstep.py', 'l1207_run.py', 'test_l1207.py']
    check(digest(ROSTER / 'results/fit.json') == SHA, 'Roster')
    check(digest(BASE / 'results/fit.json') == PARENT, 'Source')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={BASE.name: PARENT, ROSTER.name: SHA}, model=SPEC['sha256'], chunk=CHUNK)


def load(loc, paths, small):
    src, _ = archive(BASE, loc)
    roster, stats = archive(ROSTER, loc)
    catalog, _ = archive(CATALOG, loc)
    rows = roster['primary'][:CHUNK] if small else roster['primary']
    grades = {(q, d): y for q, d, y in src['grades']}
    sign = np.column_stack([direction([(a, b, docs[k], docs[k + 1]) for a, b, *docs in rows], grades)
                            for k in (0, 2)])
    family = catalog['family']
    oq = {q for r in src['selected'][:SIZE] for q in r[:2]}
    of = {family[d] for r in src['selected'][:SIZE] for d in r[2:]}
    clean = np.array([not (oq.intersection(r[:2]) or of.intersection(family[d] for d in r[2:]))
                      for r in rows])
    check(small or int(clean.sum()) == stats['neither'], 'Exposure')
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
    return [queries[q] for q in qs], [titles[d][:500] for d in ds], sign, clean


def subset(saved, clean):
    result = {}
    for name in ARMS:
        values = [ranks(saved['other' + str(i) + '_' + name][clean]).sum(0) for i in range(2)]
        result[name] = np.mean(values, axis=0).tolist()
    return dict(n=int(clean.sum()), values=result)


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
        questions, docs, sign, clean = load(loc, inputs, small)
        batches = []
        for i in range(0, len(sign), CHUNK):
            a, b = 2 * i, 2 * (i + CHUNK)
            qi, qw = encode(questions[a:b], 'query', model, tokenizer)
            di, dw = encode(docs[2 * a:2 * b], 'document', model, tokenizer)
            item = dict(qi=qi, qw=qw, di=di, dw=dw, orientation=sign[i:i + CHUNK], clean=clean[i:i + CHUNK])
            if i == 0:
                _, first = evaluate(item)
                start[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in {**item, **first}.items()}
                if not small:
                    check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Prefix')
            batches.append(item)
        data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        info, saved = evaluate(data)
        info['subset'] = subset(saved, clean)
        history[loc] = info
        print(loc, info['n'], info['means'], info['passed'], flush=True)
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
