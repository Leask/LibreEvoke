"""Can one offline veto protect an omitted positive more often than rank?"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l2_evidence_supply import roster
from l2_fiqa_run import OLD, parent, run, save
from l2_frontier_teacher import REV, TEACHER, encode, score
from l2_view_anchor import DOMAINS
from l2_views import manifest

SOURCE = '2ed924da8efb94e92df168528b2e3acfc6e9aec87670e1696e951ee115761692'
HEADER = ('<Instruct>: Given a question or claim, retrieve passages providing '
          'evidence to answer the question or verify the claim.')
SEED = 26301
NAMES = ('Teacher', 'Blank', 'Swap', 'Hybrid', 'Semantic', 'Lexical', 'Uniform')


def panel(cases):
    """Only query and passage IDs enter scoring; questions stay together."""
    by_source = defaultdict(list)
    for c in cases:
        by_source[c['source']].append(c['key'])
    swapped, pairs = {}, {}
    for keys in by_source.values():
        keys.sort()
        check(len(keys) > 1, 'Single question')
        swapped.update(zip(keys, keys[1:] + keys[:1], strict=True))
    check(len(swapped) == len(cases), 'Duplicate query')
    index = {}
    stop = []
    for case in cases:
        i = case['key']
        docs = sorted({d for t in case['trials'] for d in t['docs']})
        for d in docs:
            index[i, d] = [pairs.setdefault((k, d), len(pairs)) for k in (i, -1, swapped[i])]
        stop.append(len(pairs))
    return np.array(list(pairs), dtype=np.int64), index, stop


def credit(values, target):
    v = np.asarray(values)
    check(v.ndim == 1 and np.isfinite(v).all(), 'Bad scores')
    ties = v == v.max()
    return float(ties[target]) / ties.sum()


def inspect(cases, lookup):
    per_group, mass = [], []
    for case in cases:
        values = []
        for t in case['trials']:
            docs = t['docs']
            check(len(set(docs)) == len(docs) > 1 and t['mass'] > 0., 'Contested')
            hidden = docs.index(t['hidden'])
            model = np.stack([lookup[case['key'], d] for d in docs])
            mix = np.array(t['hybrid'])
            lex = np.array(t['lexical'])
            scores = np.column_stack((model, mix, mix - lex, lex, np.zeros_like(lex)))
            check(scores.shape == (len(docs), len(NAMES)), 'Controls')
            hit = [credit(v, hidden) for v in scores.T]
            values.append(hit)
            mass.append([t['mass'], *hit])
        per_group.append(np.mean(values, axis=0))
    return np.stack(per_group), np.stack(mass)


def report(values, mass, labels):
    totals = np.average(mass[:, 1:], axis=0, weights=mass[:, 0])
    per_source = {}
    for k in DOMAINS:
        part = values[labels == k]
        check(len(part) > 0, 'Source')
        per_source[k] = dict(zip(NAMES, part.mean(0).tolist(), strict=True))
    draws = np.random.default_rng(SEED).integers(len(values), size=(4096, len(values)))
    delta = {}
    for j, name in enumerate(NAMES[1:], 1):
        diff = values[:, 0] - values[:, j]
        ci = np.quantile(diff[draws].mean(1), [.025, .975])
        delta[name] = dict(mean=float(diff.mean()), ci=ci.tolist(),
                           plus=int((diff > 1.e-9).sum()), minus=int((diff < -1.e-9).sum()))
    beats = all(v['mean'] >= .03 and v['ci'][0] > 0. for v in delta.values())
    holds = all(v['Teacher'] >= v['Hybrid'] - .02 for v in per_source.values())
    protected = bool(totals[0] >= totals[1:].max())
    return dict(summary=dict(n=len(values), trials=len(mass), beats=beats, holds=holds,
                             protected=protected, advance=beats and holds and protected),
                mean=dict(zip(NAMES, values.mean(0).tolist(), strict=True)),
                mass=dict(zip(NAMES, totals.tolist(), strict=True)), delta=delta, per_source=per_source)


def experiment(out):
    import torch
    import transformers as hf
    import l14_teacher as ce
    from l12_witness import idle

    root, receipt = parent('j6301', SOURCE)
    check(receipt['summary']['teacher'] and ce.REV == REV and digest(Path(ce.__file__)) == TEACHER,
          'Screen or model')
    cases = json.loads((root / 'contests.json').read_text())
    pairs, index, stop = panel(cases)
    qs, gold, _ = roster()
    docs, _ = manifest()
    for c in cases:
        i = c['key']
        check(c['source'] == qs[i]['subset'], 'Source')
        for t in c['trials']:
            check(set(t['docs']).intersection(gold[i]) == {t['hidden']}, 'Label identity')
    check(len(cases) == receipt['summary']['contested'] == len({c['group'] for c in cases}), 'Components')
    folder = OLD / 'models/Qwen/Qwen3-Reranker-0.6B' / REV
    ce.verify(folder)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = hf.AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    prefix, suffix = encode(tok, [ce.PREFIX, ce.SUFFIX])
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    stamp = dict(parent=SOURCE, seed=SEED, teacher=TEACHER, revision=REV, header=HEADER, width=512,
                 dtype='bfloat16', torch=torch.__version__, transformers=hf.__version__)
    files = {'teacher.json': save(out / 'teacher.json', stamp)}
    idle()
    model, info = hf.AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(info.values()), 'Model load')
    model.eval().cuda()
    values = np.full(len(pairs), np.nan)
    lengths = np.zeros(len(pairs), dtype=int)
    paths = []
    a = 0
    for lo in range(0, len(cases), 32):
        end = min(lo + 32, len(cases))
        b = stop[end - 1]
        text = encode(tok, [' ' + docs[d] for d in pairs[a:b, 1]])
        questions = [qs[k]['query'] if k >= 0 else '' for k in pairs[a:b, 0]]
        prompts = encode(tok, [HEADER + '\n<Query>: ' + q + '\n<Document>:' for q in questions])
        batch = [prefix + q + t[:512] + suffix for q, t in zip(prompts, text, strict=True)]
        lengths[a:b] = list(map(len, text))
        check(lengths[a:b].min() > 0, 'Documents')
        values[a:b] = score(model, tok, batch)
        path = out / f'logits-{lo:04d}.npz'
        with path.open('xb') as f:
            np.savez(f, scores=values[a:b], pairs=pairs[a:b], lengths=lengths[a:b])
        files[path.name] = digest(path)
        paths.append(path)
        save(out / f'progress-{end:04d}.json', dict(lock=files['teacher.json'], start=a, end=b,
                                                  sha=files[path.name], name=path.name))
        if end in (32, 256, len(cases)):
            at = 0
            for previous in paths:
                check(digest(previous) == files[previous.name], 'Recheck hash')
                with np.load(previous, allow_pickle=False) as data:
                    finish = at + len(data['pairs'])
                    np.testing.assert_array_equal(pairs[at:finish], data['pairs'])
                    np.testing.assert_array_equal(values[at:finish], data['scores'])
                    np.testing.assert_array_equal(lengths[at:finish], data['lengths'])
                    at = finish
            check(at == b, 'Incomplete logits')
            print('Verified', end, b, flush=True)
        a = b
    lut = {k: values[v] for k, v in index.items()}
    check(np.isfinite(values).all() and (np.ptp(np.stack(list(lut.values())), axis=0) > 0.).all(), 'Logits')
    hits, mass = inspect(cases, lut)
    check(len(mass) == receipt['total']['contested'], 'Coverage')
    np.testing.assert_allclose(mass[:, 0].sum(), receipt['total']['contested_mass'])
    report_data = report(hits, mass, np.array([c['source'] for c in cases]))
    return dict(**report_data, files=files, config=stamp, parent=SOURCE, scored=len(values),
                truncated=int((lengths > 512).sum()), peak=torch.cuda.max_memory_allocated())


if __name__ == '__main__':
    run('L2.63b-veto', experiment, gpu=True)
