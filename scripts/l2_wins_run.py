"""Two-way, human-only cross-fit. Save out-of-fold codes, not raw texts."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_run import score
from l2_assignment_fit import artifacts
from l2_breadth import cohorts
import l2_factor_run as f
from l2_metrics import evaluate
from l2_probe_run import BUDGET, parent, read, SEED
from l2_rank import attach, project, RADII
from l2_wins import ARMS, FOLDS, objective
import l2_screen as base


def data():
    sha, jp, cfg = parent()
    qs, docs, sizes, y = base.panel('jp', 1536, cfg)
    path = base.ROOT / 'results/n1401'
    check(read(path / 'done.json')['receipt'] == digest(path / 'receipt.json')
          == '3f95602486aa18c9d5046834af742cfe8aa6108f3b923f6b852954e092ceb572'
          and not (path / 'failure.json').exists(), 'Predecessor')
    old = read(path / 'lock.json')
    check(digest(path / 'lock.json') == read(path / 'receipt.json')['lock'], 'Cohort lock')
    groups = cohorts(y, sizes, old['training_rows'])
    c = jp['calibration']
    lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[:len(docs)]
    check(len(docs) == 25865 and jp['cap'] == 348, 'Changed budget')
    return dict(qs=qs, docs=docs, grade=y, scale=c['scale']['matched'], cap=jp['cap'],
                offset=c['alpha'] * lex / c['scale']['lexical']), groups, sha


def learn(db, rows, blocks, predict, arm):
    params = list(blocks.parameters())
    sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
    trace = []
    for step, start in enumerate(range(0, len(rows), 4), 1):
        batch = rows[start:start + 4]
        blocks.zero_grad(set_to_none=True)
        losses = []
        for row in batch:
            i, a, b = row
            loss = objective(predict(row), db['y'][a:b], arm)
            check(torch.isfinite(loss).item(), 'Nonfinite loss')
            (loss / len(batch)).backward()
            losses.append([i, loss.item()])
        current = []
        with torch.no_grad():
            for p, g, radius in zip(params, sums, RADII, strict=True):
                g += p.grad.cpu().numpy()
                x, _ = project(g, radius * step / 50., 'Free')
                p.copy_(torch.as_tensor(x, dtype=p.dtype, device=p.device))
                current.append(float(np.linalg.norm(x)))
        trace.append(dict(step=step, losses=losses, norms=current))
    check(len(trace) == 50, 'Short schedule')
    return trace


def run(out):
    cfg = base.setup()
    db, groups, sha = data()
    zero_a = artifacts()[2]['zero']
    base.save(out / 'lock.json', dict(config=cfg, parent=sha, groups=groups, arms=ARMS,
                                     radii=RADII, seed=SEED))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    db['y'] = torch.as_tensor(db['grade'], device='cuda')
    cache = {}

    def predict(row, build=False):
        return sum(score(model, tok, db, cache, row, build))

    @torch.no_grad()
    def zero():
        for p in blocks.parameters():
            p.zero_()

    @torch.no_grad()
    def endpoint(rows, build=False):
        return np.concatenate([predict(row, build).cpu().numpy() for row in rows])

    @torch.no_grad()
    def encode(rows, folder):
        queries, documents, mixed = [], [], []
        for i, a, b in rows:
            q, d, _ = f.pair(model, tok, db, db['qs'][i:i + 1], db['docs'][a:b], cache[i], False, False)
            z = (q @ d.T).flatten() / db['scale'] + db['lex'][a:b]
            mixed.append(z.cpu().numpy())
            queries.append(sparse.csr_matrix(q.cpu().numpy()))
            documents.append(sparse.csr_matrix(d.cpu().numpy()))
        for k, items in [('q', queries), ('d', documents)]:
            sparse.save_npz(folder / (k + '.npz'), sparse.vstack(items, format='csr'), compressed=False)
        return np.concatenate(mixed)

    init = {f: endpoint(rows, True) for f, rows in groups.items()}
    check(np.array_equal(init['A'], zero_a), 'Different A origin')
    files, fit = {}, {}
    for key, target in zip(FOLDS, reversed(FOLDS), strict=True):
        train, test = groups[key], groups[target]
        y = np.concatenate([db['grade'][a:b] for _, a, b in train])
        sizes = np.array([b - a for _, a, b in train])
        for arm in ('zero', *ARMS):
            name = key + arm
            print('Begin', name)
            zero()
            folder = out / name
            folder.mkdir()
            if arm != 'zero':
                trace = learn(db, train, blocks, predict, arm)
                base.save(folder / 'trace.json', dict(rows=trace))
            z = encode(test, folder)
            local = init[key] if arm == 'zero' else endpoint(train)
            if arm == 'zero':
                check(np.array_equal(init[target], z), 'Frozen replay')
            scores = evaluate(local, y, sizes).mean(0).tolist()
            fit[name] = dict(ndcg=scores[0], strict=scores[1])
            matrices = [p.detach().cpu().numpy() for p in blocks.parameters()]
            with (folder / 'state.npz').open('xb') as stream:
                np.savez(stream, held=z, fit=local, wo=matrices[0], lift=matrices[1])
            files[name] = {p.name: digest(p) for p in folder.iterdir()}
            print('Complete', name)
    return dict(parent=sha, files=files, fit=fit, code={p.name: digest(p) for p in base.CODE.iterdir()
                                                       if p.is_file()})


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
