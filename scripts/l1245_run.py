"""Recover finite ranking decisions from larger TRAIN lists."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l14_data import raw
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l1200_locales import LOCALES
from l1202_run import encode
from l1245_listcodes import ARMS, CHUNK, MAX, MID, decision, evaluate, inventory

SOURCE = Path('../freshslates-v1244')
SHA = 'a7264040a79c51e46d23dfbcc046203a30b6af9a0e256cc9dc7700cf0e633565'


def config():
    files = ['l1-245-listcodes.md', 'l1245_run.py', 'l1245_listcodes.py', 'test_l1245.py']
    check(digest(SOURCE / 'results/fit.json') == SHA, 'Roster')
    return dict(inputs={SOURCE.name: SHA}, files={k: digest(Path(__file__).with_name(k)) for k in files},
                model=SPEC['sha256'], arms=list(ARMS), pilot=CHUNK, mid=MID, cap=MAX)


def inputs(loc, scores, n, paths):
    fp = SOURCE / 'data' / (loc + '.json')
    check(digest(fp) == scores['hashes'][loc], 'Slates')
    rows = json.loads(fp.read_text())
    cells, grades = rows['rows'][:n], rows['grades'][:n]
    qs = [q for q, _, _ in cells]
    ds = [p for _, _, items in cells for p, _ in items]
    check(len(set(qs)) == n and len(set(ds)) == len(ds), 'Repeated key')
    where = [('product_locale', '=', loc)]
    t = pq.read_table(paths[0], columns=['query_id', 'query'], use_threads=False,
                      filters=where + [('split', '=', 'train'), ('query_id', 'in', qs)])
    names = dict(zip(*t.to_pydict().values(), strict=True))
    t = pq.read_table(paths[1], columns=['product_id', 'product_title'], use_threads=False,
                      filters=where + [('product_id', 'in', ds)])
    titles = dict(zip(*t.to_pydict().values(), strict=True))
    check(len(t) == len(ds) and set(ds) == set(titles), 'Product coverage')
    for a in range(0, n, CHUNK):
        part = cells[a:a + CHUNK]
        chunks = grades[a:a + CHUNK]
        length = np.array([len(items) for _, _, items in part], dtype=np.int32)
        check([len(g) for g in chunks] == length.tolist(), 'Lengths')
        grade = np.array(['ICSE'.index(y) for y in ''.join(chunks)], dtype=np.int32)
        prompts = [names[q] for q, _, _ in part]
        docs = [titles[p][:500] for _, _, items in part for p, _ in items]
        yield prompts, docs, length, grade


def combine(items):
    return {k: np.concatenate([v[k] for v in items]) for k in items[0]}


@torch.inference_mode()
def run(small):
    idle()
    scores = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    check(scores['passed'], 'No support')
    n = CHUNK if small else min(MAX, *(r['lists'] for r in scores['history'].values()))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    paths = raw('examples'), raw('products')
    idle()
    model, tokenizer = load_model()
    history, prefix, hashes, middle = {}, {}, {}, {}
    for loc in LOCALES:
        start = time.monotonic()
        chunks = []
        for i, (qs, ds, length, grade) in enumerate(inputs(loc, scores, n, paths)):
            qi, qw = encode(qs, 'query', model, tokenizer)
            di, dw = encode(ds, 'document', model, tokenizer)
            data = dict(qi=qi, qw=qw, di=di, dw=dw, grade=grade, length=length)
            data.update(evaluate(data))
            chunks.append(data)
            if not i:
                prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in data.items()}
                if not small:
                    check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot replay')
            if len(chunks) * CHUNK == MID:
                middle[loc] = inventory(combine(chunks))
                check(middle[loc]['n'] == MID, 'Intermediate')
            if not i or (i + 1) % 8 == 0:
                print(loc, min((i + 1) * CHUNK, n), round(time.monotonic() - start, 1), flush=True)
        bundle = combine(chunks)
        history[loc] = inventory(bundle)
        check(history[loc]['n'] == n, 'Coverage')
        print(loc, history[loc], flush=True)
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **bundle)
            hashes[loc] = digest(path)
    return dict(history=history, hashes=hashes, prefix=prefix, middle=middle,
                decision={} if small else decision(history))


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
