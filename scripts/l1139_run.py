"""Replay opposite-bank ordinary rankings without fitting a new head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, load_model
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l123_run import prepare
from l127_router import match
from l149_role import predict
from l154_run import data
from l156_response import stats
from l167_basis import validate
from l167_run import gather
from l168_gate import features
from l169_run import PARENT as DOC
from l1120_crossfit import check_split
from l1124_softcells import encode
from l1132_anchorbank import replay, roster
from l1132_run import metadata
from l1134_supervision import judgments, supply
from l1135_inject import prepare_extra
from l1137_run import PARENTS
from l1138_run import PRIOR
from l1139_reciprocal import ARMS, inspect, stamp

INPUTS = {
    **PARENTS,
    'softcells-v1124': PRIOR,
    'gate-v168': DOC,
    'guarded-v1138': '7761006e531de2a654b778561245783e96de915ad3c4a324806a55c8abbcde0d',
    'contrast-v1137': '3445c2d621a80bc3a700b40cf5d287a78411dcadd1280db031601f74b7b06b13',
}


def config():
    files = ['l1-139-reciprocal.md', 'l1139_reciprocal.py', 'l1139_run.py', 'test_l1139.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS))


def results(key):
    return json.loads((Path('..') / key / 'results' / 'fit.json').read_text())['scores']


def controls(model, src, sample, k):
    _, _, pairs, noise, _ = sample
    mirrored = np.stack([pairs, pairs[:, ::-1]], axis=1).reshape(-1, 2)
    check(k == 2 and len(pairs) == 512, 'Dose')
    for key, data in [('source', pairs), ('null', noise), ('even', mirrored), ('reverse', pairs[:, ::-1])]:
        for prefix in ([''] if key == 'null' else ['', 'guard_']):
            check(model[prefix + key + '_' + src]['selection'] == stamp(data), 'Selection mismatch')


@torch.inference_mode()
def responses(d, texts, heads, model, tok):
    index, values = [], []
    n = 0
    for i in range(0, len(texts), 256):
        items = texts[i:i + 256]
        x = d[i:i + len(items)]
        pos, owner, h = gather(x, np.arange(len(items)), items, 'document', model, tok)
        row = validate(x, pos, owner, h)
        check(min(row['support'], row['mass']) >= .99, 'Peak coverage')
        hs = features(x, pos, owner, h, 'cuda')[0]
        block = [torch.tanh(hs @ head).cpu().numpy() for head in heads]
        values.append(np.stack(block))
        pos[pos >= 0] += n
        index.append(pos)
        n += len(h)
    return np.concatenate(index), np.concatenate(values, axis=1)


def bank_scores(target, bank, title, model, tok, sample, refs, folds, mode):
    src = 'b' if target == 'a' else 'a'
    small = mode == 'smoke'
    size = 32 if small else len(bank)
    items = [title[p][:500] for _, ids in bank[:size] for p in ids]
    old = Path('../anchorbank-v1132/data')
    saved = results('anchorbank-v1132')['info']

    def read(side, n):
        key = target + '-' + side
        return replay(old / ('fit-' + key + '.npz'), saved[key])[:n]

    d, q = read('document', len(items)), read('query', size)
    trained = results('guarded-v1138')['history']
    by = results('calibrated-v150')['history']
    soft = results('softcells-v1124')['history']
    doc = results('gate-v168')['history']
    heads = [torch.tensor(doc[k]['learned']['coef'], dtype=torch.float32, device='cuda') for k in folds]
    pos, response = responses(d, items, heads, model, tok)
    keys = np.column_stack([np.repeat(np.arange(size), 8), np.arange(len(items))])
    scores = np.empty((2, len(folds), len(ARMS), len(items)))
    for i, k in enumerate(folds):
        weights = np.asarray(by[k]['learned']['weights'])
        lex = predict(sample[4], *sample[1], weights)[:len(items)]
        for j, name in enumerate(ARMS):
            if name == 'soft':
                c = soft[k]['models']['both']['coef']
            else:
                c = trained[k]['models'][name + '_' + src]['coef']
            a, b, _ = encode(d, refs[k], np.asarray(c), pos, response[i], 'both')
            for side, mat in enumerate((a, b)):
                scores[side, i, j] = lex + match(q, mat, keys)
        print(target, k, 'scored', flush=True)
    return scores, pos, response


def run(mode):
    idle()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    small = mode == 'smoke'
    folds = ['1'] if small else list('01234')
    db = prepare()
    _, d, _, keys = data(db)
    refs = {k: stats(d, keys[~check_split(db, keys, [int(k)]), 1]) for k in folds}
    del db, d
    extra, count = prepare_extra()
    banks = roster()
    _, titles = metadata(banks)
    old = results('guarded-v1138')['history']
    for k in folds:
        for key in 'ab':
            controls(old[k]['models'], key, extra[key], count)
    idle()
    model, tok = load_model()
    record = {}
    for i, key in enumerate('ab'):
        sample = extra[key]
        values, pos, h = bank_scores(key, banks[i], titles, model, tok, sample, refs, folds, mode)
        check(np.isfinite(values).all(), 'Scores')
        row = dict(coverage=float(np.mean(pos >= 0)), tokens=h.shape[1])
        if not small:
            pilot = DATA / ('smoke-' + key + '.npz')
            check(receipt('smoke')['scores'][key]['sha'] == digest(pilot), 'Pilot drift')
            with np.load(pilot, allow_pickle=False) as t:
                check(np.array_equal(t['scores'][:, 0], values[:, 1, :, :256]), 'Score replay')
                check(np.array_equal(t['pos'], pos[:len(t['pos'])]), 'Index replay')
                check(np.array_equal(t['response'][0], h[1, :t['response'].shape[1]]), 'Response replay')
            grades = judgments(banks[i])
            check(supply(grades) == results('supervision-v1134')['banks'][i], 'Label drift')
            row['grid'] = inspect(grades, sample[2], values[0])
            row['headed'] = inspect(grades, sample[2], values[1])
        path = DATA / (mode + '-' + key + '.npz')
        with path.open('xb') as f:
            np.savez(f, scores=values, pos=pos, response=h)
        row['sha'] = digest(path)
        record[key] = row
    return record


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
    scores = run(mode)
    bind(dest, dict(config=setup, scores=scores))
    print(mode, list(scores))


if __name__ == '__main__':
    main()
