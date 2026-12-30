"""Capture frozen, disjoint bilingual supervision for a shared update."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l14_data import raw
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l1200_locales import LOCALES
from l1202_crosscodes import CHUNK, SIZE, direction, inspect, slots

BASE = Path('../supply-v1201')
PARENT = '06c2e354d790bc4ee08949bbb85f5972fd8585a92bfc8684ab1c5487e310e9e9'


def config():
    files = ['l1-202-crosscodes.md', 'l1202_crosscodes.py', 'l1202_run.py', 'test_l1202.py']
    check(digest(BASE / 'results/fit.json') == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={BASE.name: PARENT}, model=SPEC['sha256'], size=SIZE, chunk=CHUNK)


def load(loc, info, paths, size):
    check(loc in LOCALES and info['passed'] and info['common'] == SIZE, 'Gate')
    p = BASE / 'data' / (loc + '.json')
    check(digest(p) == info['hashes'][loc], 'Supply')
    data = json.loads(p.read_text())
    rows = data['selected'][:size]
    sign = direction(rows, {(q, d): y for q, d, y in data['grades']})
    qs = [q for pair in rows for q in pair[:2]]
    ds = [d for pair in rows for d in pair[2:]]
    check(len(set(qs)) == len(set(ds)) == 2 * size, 'Repeated input')
    where = [('product_locale', '=', loc)]
    tab = pq.read_table(paths[0], columns=['query_id', 'query'], use_threads=False,
                        filters=where + [('split', '=', 'train'), ('query_id', 'in', qs)])
    queries = dict(zip(*tab.to_pydict().values(), strict=True))
    tab = pq.read_table(paths[1], columns=['product_id', 'product_title'], use_threads=False,
                        filters=where + [('product_id', 'in', ds)])
    titles = dict(zip(*tab.to_pydict().values(), strict=True))
    check(len(tab) == len(ds), 'Product map')
    return [queries[q] for q in qs], [titles[d][:500] for d in ds], sign


def encode(rows, role, model, tokenizer):
    order = np.argsort(list(map(len, rows)), kind='stable')
    prefix = model.settings['prompts'][role]
    chunks = []
    for i in range(0, len(order), 16):
        data = tokenizer([prefix + rows[k] for k in order[i:i + 16]], padding=True,
                         truncation=False, return_tensors='pt').to('cuda')
        check(data.input_ids.shape[1] <= 8192, 'Length')
        x = model(input_ids=data.input_ids, attention_mask=data.attention_mask,
                  task=role)['sentence_embedding']
        chunks.append(sparse.csr_matrix(x.float().cpu().numpy()))
    return slots(sparse.vstack(chunks, format='csr')[np.argsort(order)], 64 if role == 'query' else 384)


@torch.inference_mode()
def run(small):
    idle()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    parent = json.loads((BASE / 'results/fit.json').read_text())['scores']
    inputs = raw('examples'), raw('products')
    idle()
    model, tokenizer = load_model()
    start, history, hashes = {}, {}, {}
    size = CHUNK if small else SIZE
    for loc in LOCALES:
        questions, docs, sign = load(loc, parent, inputs, size)
        batches = []
        for i in range(0, size, CHUNK):
            sub = slice(2 * i, 2 * (i + CHUNK))
            qi, qw = encode(questions[sub], 'query', model, tokenizer)
            di, dw = encode(docs[sub], 'document', model, tokenizer)
            item = dict(qi=qi, qw=qw, di=di, dw=dw, orientation=sign[i:i + CHUNK])
            if i == 0:
                start[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in item.items()}
                if not small:
                    check(receipt('smoke')['scores']['start'][loc] == start[loc], 'Pilot drift')
            batches.append(item)
        data = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        history[loc] = inspect(data)
        print(loc, history[loc], flush=True)
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **data)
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
