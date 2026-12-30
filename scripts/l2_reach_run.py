"""L2.5b: replay saved students on the 199 training lists. No optimizer."""

import argparse
from copy import deepcopy
import fcntl
import gc
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import controls, CONTROL
import l2_cut as cut
import l2_factor_run as f
from l2_metrics import one
from l2_pool import _posting_ids
from l2_probe import attach
from l2_probe_run import read, SEED
import l2_reach as audit
import l2_screen as base

SOURCE = base.ROOT / 'results/j02'
TRAIN = 'e8c3733a9a92d00faa1661bc095ca375e7aed9f1794745993d4f615e705d0464'
EVAL = '4f02dfb0e0d56c2b8f2c2d57ae592104dade8977bff589ab69541af7cb52c68e'


def verified(path, sha):
    check(not (path / 'failure.json').exists()
          and read(path / 'done.json')['receipt'] == digest(path / 'receipt.json') == sha,
          'Not a verified source')
    return read(path / 'receipt.json')


def parents(lock):
    rc = verified(SOURCE, TRAIN)
    score = verified(SOURCE.parent / 'vj02', EVAL)
    check(score['parent'] == TRAIN and not score['eligible'], 'Wrong parent decision')
    check(digest(SOURCE / 'lock.json') == rc['lock']
          and digest(SOURCE / 'preflight.json') == rc['checks'], 'Source hashes')
    before = read(SOURCE / 'lock.json')
    for k, v in before['config']['code'].items():
        if k.endswith('.py'):
            check(lock['config']['code'].get(k) == v, 'Changed source ' + k)
    controls(lock)
    weights = {'C': CONTROL / 'C-weights.npz'}
    for arm in cut.ARMS:
        manifest = SOURCE / (arm + '.json')
        check(digest(manifest) == rc['files'][arm], 'Arm digest')
        weights[arm] = SOURCE / arm / 'weights.npz'
        check(digest(weights[arm]) == read(manifest)['files']['weights.npz'], 'Weight digest')
    return weights, read(SOURCE / 'preflight.json')['trace']


@torch.no_grad()
def run(out):
    db = f.prepare(out)
    lock = read(out / 'lock.json')
    weights, reference = parents(lock)
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    initial = deepcopy(blocks.state_dict())
    states = {}
    for arm, path in weights.items():
        with np.load(path, allow_pickle=False) as w:
            states[arm] = {k: torch.from_numpy(w[k]).cuda() for k in w.files}
    labels = torch.as_tensor(db['grade'], device='cuda')
    offset = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    scale = db['scale']
    rows, arms = [], {k: [] for k in weights}
    for j, ((i, a, b), key) in enumerate(zip(db['rows'], cut.plan(), strict=True)):
        blocks.load_state_dict(initial)
        cache = {}
        hard, docs, n = f.pair(model, tok, db, db['qs'][i:i + 1], db['docs'][a:b],
                               cache, True, False)
        batch = cache['q'][0][0]
        wide, _, c = f.forward(model, batch, 'query', cut.K + cut.BAND)
        q, _, stat = cut.objective(wide, docs, scale, offset[a:b], labels[a:b], key, 'Exchange')
        check(not n and not c.item() and torch.equal(hard, q) and stat == reference[j]
              and stat[0] == cut.BAND, 'Replay mismatch')
        ids = _posting_ids(wide, cut.K + cut.BAND)[0]
        exits, entries = ids[48:64].flip(0), ids[64:]

        def effects(which):
            return (docs[:, which].T.double() * wide[0, which, None].double()).cpu().numpy() / scale

        def scores(code):
            return ((code @ docs.T).flatten() / scale + offset[a:b]).double().cpu().numpy()

        z, y = scores(q), db['grade'][a:b]
        before = one(z, y)[0]
        results = audit.inspect(z, y, effects(entries), effects(exits))
        rows.append(audit.outcome(*results))
        for arm, state in states.items():
            blocks.load_state_dict(state)
            student, _, censored = f.forward(model, batch, 'query', cut.K)
            check(not censored.item(), 'Censored query')
            chosen = torch.where(student[0] > 0)[0].cpu().numpy()
            change = one(scores(student), y)[0] - before
            arms[arm].append(audit.realized(chosen, entries.cpu().numpy(), exits.cpu().numpy(),
                                            *results[:2], change))
        if j % 64 == 0:
            print('replayed', j + 1)
    report = audit.summarize(rows, arms)
    base.save(out / 'trace.json', dict(rows=rows, arms=arms))
    print('Decision', report['checks'])
    return dict(**report, source=TRAIN, evaluation=EVAL, trace=digest(out / 'trace.json'),
                weights={k: digest(v) for k, v in weights.items()},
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
