"""Full-corpus CPU sparse evaluation after all paired heads have been frozen."""

import json
import time

import numpy as np
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import parent, run
from l2_marginal import metric
from l2_partner import ARMS
from l2_partner_audit import restore
from l2_partner_fit import ANCHOR
from l2_partner_metrics import compare, decide
from l2_view_anchor import VIEW, cost, substrate, table, visit

TRAIN = '14c74d250318d23ec2783de95c71f58a8982caf8ec668952b1961dc96a960441'


def experiment(out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    folder, training = parent('p5201', TRAIN)
    frozen = json.loads((folder / 'freeze.json').read_text())
    check(training['parent'] == frozen['parent'] == ANCHOR and len(frozen['files']) == 15, 'Models')
    for name, pin in frozen['files'].items():
        check(pin == training['files'][name], 'Model integrity')
    base, _ = parent('a5201', ANCHOR)
    root, _ = parent('u5201', VIEW)
    roles, q, d, lq, ld = substrate()
    lq = lq.astype(float)
    with np.load(base / 'anchors.npz', allow_pickle=False) as ref:
        np.testing.assert_array_equal(roles['ids'], ref['ids'])
        np.testing.assert_array_equal(roles['folds'], ref['folds'])
        np.testing.assert_array_equal(roles['groups'], ref['components'])
        alpha = ref['alpha']
        expected = {k: ref[k] for k in ('Hybrid', 'Lexical', 'Semantic', 'visits')}
    queries, audit = restore(root, folder, roles, q, d, lq, ld, alpha)
    torch.cuda.empty_cache()
    queries['Hybrid'] = cut(q, 64).astype(float)
    dt, lt = d.T.tocsr(), ld.T.tocsr()
    terms = visit(lq, lt)
    work = {k: visit(x, dt) + terms for k, x in queries.items()}
    np.testing.assert_array_equal(work['Hybrid'], expected['visits'])
    check(all((v <= work['Hybrid']).all() for v in work.values()), 'Per-query cost violation')
    costs = {k: cost(v) for k, v in work.items()}
    n = q.shape[0]
    result = {k: np.empty((n, 2)) for k in (*ARMS, 'Hybrid', 'Semantic', 'Lexical')}
    scale = alpha[roles['folds']]
    start = time.monotonic()
    for i in range(0, n, 16):
        sl = slice(i, i + 16)
        words = (lq[sl] @ lt).toarray()
        mixed = words * scale[sl, None]
        for name, v in queries.items():
            semantic = (v[sl] @ dt).toarray()
            for j, target in enumerate(roles['gold'][sl]):
                if name == 'Hybrid':
                    result['Semantic'][i + j] = metric(semantic[j], target)[0, :2]
                    result['Lexical'][i + j] = metric(words[j], target)[0, :2]
                result[name][i + j] = metric(semantic[j] + mixed[j], target)[0, :2]
        if i + len(words) in (32, 256, 1024, n):
            print('Sparse readout', i + len(words), round(time.monotonic() - start, 1), flush=True)
    for k in ('Hybrid', 'Lexical', 'Semantic'):
        np.testing.assert_allclose(result[k], expected[k], rtol=0., atol=1.e-12)
    report, delta = compare(roles, result)
    path = out / 'readout.npz'
    with path.open('xb') as f:
        np.savez(f, ids=roles['ids'], component=roles['groups'], folds=roles['folds'], **result,
                 **{'cost_' + k: v for k, v in work.items()})
    summary = dict(queries=n, documents=d.shape[0], peak=torch.cuda.max_memory_allocated(),
                   **decide(delta, costs))
    return dict(parent=TRAIN, summary=summary, files={path.name: digest(path)}, audit=audit, costs=costs,
                macro=report, table=table(roles, result), delta=delta)


if __name__ == '__main__':
    run('L2.52d-sparse-readout', experiment, gpu=True)
