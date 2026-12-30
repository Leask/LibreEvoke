"""Recover two independent development banks without relevance."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l14_data import US, raw
from l15_slates import OUT, receipt
from l19_context import SPEC
from l1132_anchorbank import agreement, chunks, compact, roster, save

PARENT = '32b81cafdb2f553f0f521c5766ebb8ba2be615128d30ec4ad959c3dfe347806d'


def config():
    files = ['l1-132-anchorbank.md', 'l1132_anchorbank.py', 'l1132_run.py', 'test_l1132.py']
    check(digest(Path('../banks-v1131/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, model=SPEC['sha256'])


def metadata(banks):
    qs = [q for bank in banks for q, _ in bank]
    docs = [p for bank in banks for _, row in bank for p in row]
    filters = US[:1] + [('split', '=', 'train'), ('small_version', '=', 0)]
    t = pq.read_table(raw('examples'), columns=['query_id', 'query'], use_threads=False,
                      filters=filters + [('query_id', 'in', qs)])
    names = dict(zip(*t.to_pydict().values()))
    t = pq.read_table(raw('products'), columns=['product_id', 'product_title'], use_threads=False,
                      filters=US[:1] + [('product_id', 'in', docs)])
    titles = dict(zip(*t.to_pydict().values()))
    check(set(names) == set(qs) and len(docs) == len(t) == len(titles), 'Metadata')
    return names, titles


@torch.inference_mode()
def codes(text, role, model, tok):
    prefix = model.settings['prompts'][role]
    blocks = []
    for ix in chunks(text, 32 if role == 'query' else 256):
        rows = []
        for start in range(0, len(ix), 16):
            batch = [prefix + text[j] for j in ix[start:start + 16]]
            data = tok(batch, padding=True, truncation=False, return_tensors='pt').to('cuda')
            check(data.input_ids.shape[1] <= 8192, 'Length')
            y = model(input_ids=data.input_ids, attention_mask=data.attention_mask, task=role)
            rows.append(sparse.csr_matrix(y['sentence_embedding'].float().cpu().numpy()))
        blocks.append(sparse.vstack(rows, format='csr')[np.argsort(ix)])
    mat = compact(sparse.vstack(blocks, format='csr'), 64 if role == 'query' else 384)
    check(mat.shape[0] == len(text), 'Length mismatch')
    return mat


def run(mode):
    banks = roster()
    small = mode == 'smoke'
    if small:
        banks = [v[:32] for v in banks]
    pilot = {} if small else receipt('smoke')['scores']['info']
    names, titles = metadata(banks)
    idle()
    model, tok = load_model()
    info = {}
    docs = []
    for name, bank in zip(('a', 'b'), banks, strict=True):
        qs = [names[q] for q, _ in bank]
        items = [titles[p][:500] for _, row in bank for p in row]
        for role, text in [('query', qs), ('document', items)]:
            y = codes(text, role, model, tok)
            key = name + '-' + role
            info[key] = save(mode, key, y, pilot.get(key))
            print(key, info[key]['nnz'], flush=True)
            if role == 'document':
                docs.append(y)
    return dict(info=info, overlap=agreement(*docs), peak=torch.cuda.max_memory_allocated())


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode)))


if __name__ == '__main__':
    main()
