"""Recover unused query slots and bound their effect on gold preferences."""

import argparse
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l123_run import prepare
from l126_witness import texts
from l149_role import predict
from l149_run import evidence
from l154_run import LEX
from l162_prune import contribution
from l162_run import study
from l164_run import panel
from l199_reserveq import reserve, screen

PARENT = 'dbe81564caa3751c67b9628b18fc9a0c5091b1fe30836549a56d242dc5c0e3ee'


def config():
    files = ['l1-99-reserveq.md', 'l199_reserveq.py', 'l199_run.py', 'test_l199.py']
    check(digest(Path('../sources-v198/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, lexical=LEX, model=SPEC['sha256'])


@torch.inference_mode()
def extract(q, ids, raw, selected):
    idle()
    model, tok = load_model()
    torch.backends.cuda.matmul.allow_tf32 = False
    prefix = model.settings['prompts']['query']
    extra = np.zeros((len(ids), 64), np.int32)
    weight = np.zeros((len(ids), 64), np.float32)
    matches = np.zeros(len(ids), np.int32)
    order = selected[np.argsort([len(raw[ids[i]]) for i in selected], kind='stable')]
    for start in range(0, len(order), 16):
        batch = order[start:start + 16]
        tokens = tok([prefix + raw[ids[i]] for i in batch], padding=True,
                     truncation=False, return_tensors='pt').to('cuda')
        output = model(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask,
                       task='query', max_active_dims=128)['sentence_embedding']
        for i, scores in zip(batch, output.float().cpu().numpy(), strict=True):
            part = slice(q.indptr[i], q.indptr[i + 1])
            tail, matches[i] = reserve(scores, q.indices[part], q.data[part].min())
            extra[i, :len(tail)] = tail
            weight[i, :len(tail)] = scores[tail]
    overlap = matches[selected].mean() / 64.
    check(overlap >= .99 and np.array_equal(weight, weight.astype('e')), 'Replay')
    return extra, weight, float(overlap)


def run(small, mode):
    db = prepare()
    keys, paired, by = panel(db)
    q, d, compressed, _, _, _, x = study(db)
    qi, di = compressed.T
    ids = np.unique(keys[:, 0])
    orig, raw, _ = texts(db)
    check(np.array_equal(keys, orig) and np.array_equal(ids[qi], keys[:, 0]), 'IDs')
    held = db['block'] == 1 if small else np.ones(len(keys), bool)
    selected = np.unique(qi[held])
    extra, weight, overlap = extract(q, ids, raw, selected)
    count = (weight > 0.).sum(1)
    z = np.zeros((len(keys), 64))
    used = np.flatnonzero(held)
    for start in range(0, len(used), 2048):
        i = used[start:start + 2048]
        z[i] = contribution(d, di[i], extra[qi[i]], weight[qi[i]])
    row, dw, qw, role, _ = evidence(db)
    base = np.full(len(keys), np.nan)
    sets = dict(dual=db['dual'], ordinary=db['ordinary'], agree=paired['agree'][0])
    tables = {}
    for fold in np.unique(db['block'][held]):
        take = db['block'] == fold
        w = np.array(by[str(fold)]['learned']['weights'])
        base[take] = (db['sem'] + predict(len(keys), row, dw, qw, role, w))[take]
        tables[str(fold)] = {
            k: screen(ix[take[ix[:, 0]]], qi, base, x, z, count, db['group'])
            for k, ix in sets.items()
        }
    path = DATA / (mode + '-query.npz')
    with path.open('xb') as f:
        np.savez(f, ids=ids[selected], extra=extra[selected], weight=weight[selected])
    item = dict(queries=len(selected), overlap=overlap, count=int(count.sum()),
                enough=int((count >= 4).sum()), hits=int((z > 0.).sum()), sha=digest(path))
    return dict(features=dict(query=item), tables=tables, peak=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists() and not list(DATA.glob(mode + '-*.npz')), 'Existing data')
    setup = config()
    if mode == 'fit':
        sm = receipt('smoke')
        check(sm['config'] == setup, 'Smoke mismatch')
        for role, info in sm['features'].items():
            check(info['sha'] == digest(DATA / ('smoke-' + role + '.npz')), 'Smoke integrity')
    bind(dest, dict(config=setup, **run(mode == 'smoke', mode)))


if __name__ == '__main__':
    main()
