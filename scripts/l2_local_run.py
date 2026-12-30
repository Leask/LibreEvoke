"""Read-only L2.2e CPU audit. No live GPU or w01 dependency."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
import l2_screen as base
from l2_local import measure
from l2_metrics import describe, evaluate
from l2_probe_run import BUDGET, SOURCE, parent

FIT = 1536
EXPECTED = '617fef293f3afc848b78acdeb809cb41a89d7b297aa4bc6106fea3f850b740b6'


def inputs():
    sha, jp, prev = parent()
    check(sha == EXPECTED and jp['cap'] == 348, 'Unknown baseline')
    for key, mod in list(sys.modules.items()):
        if key.startswith(('l1', 'l2')) and getattr(mod, '__file__', None):
            path = Path(mod.__file__)
            if path.name in prev['code']:
                check(digest(path) == prev['code'][path.name], 'Code drift: ' + key)
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as data:
        sizes = data['length'][:FIT]
        end = sizes.sum()
        grade = data['grade'][:end]
        scores = {k: data[k][:end] for k in ('teacher', 'blank')}
    scores['lexical'] = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[:end]
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:FIT]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:end], jp['cap'])
    scores['matched'], _ = describe(q, d, sizes)
    cal = jp['calibration']
    scale = cal['scale']
    ref = scores['matched'] / scale['matched'] + cal['alpha'] * scores['lexical'] / scale['lexical']
    for key, vector in dict(matched_mix=ref, **scores).items():
        if key != 'blank':
            actual = np.nanmean(evaluate(vector, grade, sizes), axis=0)
            check(np.allclose(actual, jp['fit']['metrics'][key], atol=1.e-12, rtol=0),
                  'FIT reference drift ' + key)
    return ref, scores, grade, sizes


def audit():
    ref, scores, grade, sizes = inputs()
    result, rows = measure(ref, scores, grade, sizes)
    hashes = {f.name: digest(f) for f in sorted(base.CODE.iterdir()) if f.is_file()}
    return dict(parent=EXPECTED, code=hashes, digest=sha256(rows.tobytes()).hexdigest(),
                **result), rows


if __name__ == '__main__':
    check(len(sys.argv) == 1, 'No run parameters')
    report, _ = audit()
    print(json.dumps(report, allow_nan=False, sort_keys=True))
