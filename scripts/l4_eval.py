"""One immutable full-corpus readout per L4.1 arm, not model selection."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

from l4_credit import ARMS, SEEDS, inputs, network, predict
from l4_encode import Encoder, ROOT, check, record, save, sha, supply, verify
from l4_judge import interval
from l4_score import LEX, baseline, encoded, ranks, semantic, traverse
from l4_wikiqa import digest, stable


def difference(a, b):
    x = a - b
    return dict(ndcg=interval(x[:, 0]), recall=interval(x[:, 1]),
                win=int((x[:, 0] > 1e-12).sum()), loss=int((x[:, 0] < -1e-12).sum()),
                tied=int((abs(x[:, 0]) <= 1e-12).sum()))


def evaluate(scores, frozen, panel):
    result = ranks(scores, panel)
    fresh = []
    for i, item in enumerate(panel):
        old = np.argsort(-frozen[i], kind='stable')[:10]
        new = np.argsort(-scores[i], kind='stable')[:10]
        diff = set(new) - set(old)
        unseen = diff - set(map(int, item['marks']))
        fresh.append([len(diff), len(unseen)])
    return result, np.asarray(fresh)


def summarize(table, fresh):
    report = {}
    for arm in ARMS:
        data = np.stack([table[f'{s}-{arm}'] for s in SEEDS])
        table[arm] = data.mean(0)
        report[arm] = dict(pooled=table[arm].mean(0).tolist(),
                           seeds=data.mean(1).tolist(),
                           new_and_unjudged=np.stack([fresh[f'{s}-{arm}']
                                                      for s in SEEDS]).sum(1).tolist())
    old = table['frozen']
    good = old[:, 2] == 1
    comparisons = {k: difference(table['E'], table[k]) for k in ('P', 'H', 'frozen', 'sae')}
    primary = comparisons['P']
    preserved = difference(table['E'][good], old[good]) if good.any() else None
    by_seed = {name: [(table[f'{s}-E'][:, 0] - table[f'{s}-{name}'][:, 0]).mean().item()
                      for s in SEEDS] for name in ('P', 'H')}
    return dict(arms=report, effects=comparisons, seed_ndcg=by_seed,
                already_first=int(good.sum()), retained=preserved,
                primary=primary['ndcg'],
                direction=bool(all(comparisons[k]['ndcg'][0] > 0 for k in ('P', 'H', 'frozen'))
                               and comparisons['frozen']['recall'][0] >= -.002
                               and preserved and preserved['ndcg'][0] >= -.002))


def read_heads(src, q):
    check(json.loads((src / 'summary.json').read_text())['code']
          == sha(Path(__file__).with_name('l4_credit.py')), 'Head source')
    basis = np.load(src / 'basis.npy', allow_pickle=False)
    x, w = [torch.from_numpy(a).cuda() for a in inputs(q, basis)]
    results, reversions = {}, {}
    for seed in SEEDS:
        for arm in ARMS:
            name = f'{seed}-{arm}'
            head = network().cuda().eval()
            with np.load(src / (name + '.npz'), allow_pickle=False) as weights:
                head.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
            values, count = predict(head, x, w)
            results[name] = values.cpu().numpy().astype(np.float16)
            reversions[name] = count
    return results, reversions


def main(out, corpus, cp, trained, tp):
    source = supply()
    docs = json.loads((source / 'docs.json').read_text())
    src = verify(ROOT / 'runs' / corpus, cp)
    d = encoded(src, 'document', docs)
    heads = verify(ROOT / 'runs' / trained, tp)
    questions = [x['query'] for x in json.loads((source / 'dev.json').read_text())]
    check(len(questions) == 96, 'Development size')
    enc = Encoder()
    rows, witnesses = [], {}
    for text in questions:
        row, identity, witness = enc.row('query', text)
        rows.append(row)
        witnesses[digest(text)] = [identity, witness]
    save(out / 'witness.json', witnesses)
    record(out, 'query-0000', rows)
    q = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    changed, reverted = read_heads(heads, q)
    np.savez(out / 'weights.npz', **changed)
    panel = json.loads((source / 'dev.json').read_text())
    fixed, control = baseline(docs, panel, q, d)
    table = {k: ranks(v, panel) for k, v in fixed.items()}
    docs_sparse = semantic(d)
    fresh = {}
    scores, visits = traverse(semantic(q), docs_sparse)
    check(np.array_equal(scores, fixed['sae']), 'Frozen replay')
    for name, values in changed.items():
        tmp = dict(q, weights=values)
        sae, work = traverse(semantic(tmp), docs_sparse)
        check(np.array_equal(work, visits), 'Work changed')
        table[name], fresh[name] = evaluate(sae + LEX * fixed['bm25'], fixed['frozen'], panel)
    analysis = summarize(table, fresh)
    np.savez(out / 'metrics.npz', **table)
    summary = dict(controls=control, reverted=reverted, study=analysis)
    save(out / 'summary.json', summary)
    print(stable(summary))


if __name__ == '__main__':
    with torch.inference_mode():
        main(Path(sys.argv[1]), *sys.argv[2:])
