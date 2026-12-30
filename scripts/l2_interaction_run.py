"""L2.6a: measure native context and lifted geometry on the JP FIT panel."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch
from torch.nn import functional as F

from l1_encode import check, digest
from l11_metrics import cut
from l12_witness import idle
from l2_budget import cost
from l2_interaction import scores, judge
from l2_metrics import describe, evaluate
from l2_pool import pool
from l2_probe_run import BUDGET, SOURCE, parent
import l2_screen as base

FIT = 1536


def prepare(out):
    sha, info, old = parent()
    cfg = base.setup()
    for key, value in old.items():
        if key != 'code':
            check(cfg[key] == value, 'Source drift: ' + key)
    for key in ('l2_screen.py', 'l2_metrics.py', 'l2_budget.py'):
        check(cfg['code'][key] == old['code'][key], 'Panel code drift')
    base.save(out / 'lock.json', dict(parent=sha, config=cfg, fit=FIT, split=256))
    qs, docs, sizes, y = base.panel('jp', FIT, cfg)
    n = len(docs)
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as ref:
        check(np.array_equal(y, ref['grade'][:n])
              and np.array_equal(sizes, ref['length'][:FIT]), 'FIT roster')
    check(info['cap'] == 348 and n == 25865, 'FIT size')
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:FIT]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:n], 348)
    check(np.array_equal(cost(q, d), info['fit']['cost']['matched']), 'Posting work')
    sem, _ = describe(q, d, sizes)
    lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[:n]
    c = info['calibration']
    z = sem / c['scale']['matched'] + c['alpha'] * lex / c['scale']['lexical']
    check(np.allclose(np.nanmean(evaluate(z, y, sizes), axis=0),
                      info['fit']['metrics']['matched_mix'], atol=1.e-12, rtol=0.), 'Mixed baseline')
    return qs, docs, sizes, y, q, d, z, sha


def extract(model, tok, texts, role, expected):
    context, lifted, counts = [], [], []
    cap = 64 if role == 'query' else 348
    for i in range(0, len(texts), 16):
        batch = base.tokens(model, tok, texts[i:i + 16], role)
        h = model.backbone(**{k: batch[k] for k in (
            'input_ids', 'attention_mask', 'token_type_ids') if k in batch}).last_hidden_state
        for layer in model.projections:
            h = layer(h)
        mask = batch.attention_mask.bool()
        if role == 'document' and model.config.skip_token_ids:
            mask = mask & ~torch.isin(batch.input_ids, torch.tensor(
                model.config.skip_token_ids, device=mask.device))
        owners = torch.arange(len(h), device=mask.device)[:, None].expand_as(mask)[mask]
        htok = F.normalize(h[mask], dim=-1).half().float()
        check(htok.shape[1] == 128 and model.settings['token_k'] == 32, 'Model shape')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = torch.cat([model.head(x) for x in htok.split(model.settings['head_chunk_size'])])
        gate = model.head.gate_relu_phi
        code, _, c = pool(logits, owners, gate, rows=len(h), token_k=32, budget=cap)
        check(not c.item() and np.array_equal(code.cpu().numpy(), expected[i:i + 16].toarray()),
              'Posting mismatch: ' + role)
        values, ids = logits.topk(32, dim=1)
        weights = F.normalize(values.float().relu() * gate.float().relu()[ids], dim=1)
        m = len(values)
        a = sparse.csr_matrix((weights.cpu().numpy().ravel(), ids.cpu().numpy().ravel(),
                               np.arange(m + 1) * 32), shape=(m, logits.shape[1]))
        a.eliminate_zeros()
        a.sort_indices()
        lifted.append(a)
        counts.append(mask.sum(1).cpu().numpy())
        context.append(htok.cpu().numpy())
        del logits
    return dict(H=np.vstack(context), A=sparse.vstack(lifted, format='csr')), np.concatenate(counts)


@torch.inference_mode()
def run(out):
    qs, docs, sizes, y, q, d, baseline, sha = prepare(out)
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    chunks, files = [], {}
    counts = {name: 0 for name in ('query', 'document', 'query_zero', 'document_zero')}
    a = 0
    for i in range(0, FIT, 32):
        here = sizes[i:i + 32]
        b = a + int(here.sum())
        qt, qlen = extract(model, tok, qs[i:i + 32], 'query', q[i:i + 32])
        dt, dlen = extract(model, tok, docs[a:b], 'document', d[a:b])
        for k, views in [('query', qt), ('document', dt)]:
            counts[k] += views['H'].shape[0]
            counts[k + '_zero'] += int((np.diff(views['A'].indptr) == 0).sum())
        piece = dict(base=baseline[a:b])
        for stage in ('H', 'A'):
            data = scores(qt[stage], dt[stage], qlen, dlen, here)
            for name, values in data.items():
                check(values.shape == (b - a,) and np.isfinite(values).all(), 'Score shape')
                piece[stage + '_' + name] = values
        path = out / f'block-{i:04d}.npz'
        with path.open('xb') as stream:
            np.savez(stream, **piece)
        files[path.name] = digest(path)
        chunks.append(piece)
        if i == 0 or (i + 32) % 256 == 0:
            print('verified queries', i + 32, b, counts)
        if i + 32 == 256:
            base.save(out / 'pilot.json', dict(files=files, counts=counts))
        a = b
    check(len(files) == 48 and a == len(y), 'Panel')
    combined = {k: np.concatenate([v[k] for v in chunks]) for k in chunks[0]}
    report = judge(combined, y, sizes)
    print('checks', report['checks'])
    return dict(**report, parent=sha, counts=counts, files=files,
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU or name')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            record = run(out)
            base.save(out / 'receipt.json', dict(
                **record, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
