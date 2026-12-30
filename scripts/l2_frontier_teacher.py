"""FiQA frontier evidence quality: no end-user reranking or forced positives."""

from pathlib import Path
import time

import numpy as np

from l1_encode import check, digest
from l2_fiqa import source
from l2_fiqa_run import OLD, parent, run, save
from l2_frontier import grade
from l2_marginal_run import SOURCE

POOL = '6d2918e42138f3f84e38d834d863016b246eaeff7d2a2f10a37d351e8b9a7839'
REV = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
HEADER = '<Instruct>: Given a financial question, retrieve passages that answer the question.'
TEACHER = 'e25de4a9d1a69ff23f33a90b564c872b0b7346f0f9365600d61c6dfb08d7829d'


def batches(length):
    order = np.argsort(length, kind='stable')
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and end - start < 32 and length[order[end]] * (end + 1 - start) <= 8192:
            end += 1
        yield order[start:end]
        start = end


def encode(tokenizer, texts):
    return tokenizer(texts, add_special_tokens=False, padding=False, truncation=False,
                     return_attention_mask=False).input_ids


def score(model, tok, sequences):
    import torch

    yes, no = [tok.convert_tokens_to_ids(s) for s in ('yes', 'no')]
    check(yes != no and encode(tok, ['yes', 'no']) == [[yes], [no]], 'Tokens')
    lengths = np.array(list(map(len, sequences)))
    check(lengths.max() < 2048, 'Long header')
    scores = np.full(len(sequences), np.nan)
    with torch.no_grad():
        for ix in batches(lengths):
            inputs = tok.pad({'input_ids': [sequences[i] for i in ix]}, padding=True, return_tensors='pt')
            check(inputs.input_ids.numel() <= 8192, 'Batch budget')
            pred = model(**inputs.to('cuda'), use_cache=False, logits_to_keep=1)
            logits = pred.logits[:, -1].float()
            scores[ix] = (logits[:, yes] - logits[:, no]).cpu().numpy()
    check(np.isfinite(scores).all(), 'Teacher output')
    return scores


def metrics(table, lengths, relevant, counts):
    result = []
    start = 0
    for length, total in zip(lengths, counts, strict=True):
        sl = slice(start, start + length)
        result.append([grade(x, relevant[sl], total) for x in table[sl].T])
        start += length
    check(start == len(table), 'Metric length')
    return np.asarray(result)


def summary(base, extra, components):
    names = ('Anchor', 'All', 'Teacher', 'Blank')
    result = np.column_stack((base, extra))
    _, c = np.unique(components, return_inverse=True)
    weight = np.bincount(c)
    rng = np.random.default_rng(23901)
    draws = rng.integers(len(weight), size=(4096, len(weight)))
    den = weight[draws].sum(axis=1)
    comparisons = {}
    for k in (0, 1, 3):
        x = result[:, 2] - result[:, k]
        sample = np.bincount(c, weights=x)[draws].sum(axis=1) / den
        comparisons[names[k]] = dict(mean=float(x.mean()), ci=np.quantile(sample, [.025, .975]).tolist(),
                                     gains=int((x > 1.e-8).sum()), losses=int((x < -1.e-8).sum()))
    passed = (all(v['mean'] >= .005 and v['ci'][0] > 0. for v in comparisons.values())
              and comparisons['Anchor']['gains'] > comparisons['Anchor']['losses'])
    groups = {}
    moves = base[:, 1] - base[:, 0]
    for label, mask in [('helped', moves > 1.e-8), ('harmed', moves < -1.e-8), ('flat', abs(moves) <= 1.e-8)]:
        shift = (result[:, 2] - result[:, 0])[mask]
        groups[label] = dict(count=len(shift), gains=int((shift > 1.e-8).sum()), losses=int((shift < -1.e-8).sum()),
                             mean=float(shift.mean()) if len(shift) else None)
    return dict(summary=dict(passed=passed, queries=len(base), means=dict(zip(names, result.mean(0).tolist()))),
                delta=comparisons, descriptive=groups)


def experiment(out):
    import torch
    import transformers as hf
    import l14_teacher as ce
    from l12_witness import idle

    pool, r = parent('f4201', POOL)
    check(r['source'] == SOURCE and r['summary']['passed'], 'Frontier')
    check(digest(Path(ce.__file__)) == TEACHER and ce.REV == REV, 'Model contract')
    with np.load(pool / 'pool.npz', allow_pickle=False) as z:
        data = dict(z)
    qs, pos, docs, comp, held, _, _ = source(OLD)
    ids = data['ids']
    check(np.array_equal(ids, np.flatnonzero(~held)), 'Questions')
    check(np.array_equal(comp[ids], data['components']), 'Components')
    edges = np.r_[0, np.cumsum(data['lengths'])]
    for j, i in enumerate(ids):
        sl = slice(edges[j], edges[j + 1])
        check(np.array_equal(np.isin(data['docs'][sl], pos[i]), data['relevant'][sl])
              and len(pos[i]) == data['total'][j], 'Positive alignment')
    folder = OLD / 'models/Qwen/Qwen3-Reranker-0.6B' / REV
    ce.verify(folder)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = hf.AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    prefix, suffix = encode(tok, [ce.PREFIX, ce.SUFFIX])
    torch.set_num_threads(1)
    torch.manual_seed(23901)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = {}
    stamp = dict(pool=POOL, source=SOURCE, teacher=TEACHER, revision=REV, header=HEADER, width=512,
                 dtype='bfloat16', torch=torch.__version__, transformers=hf.__version__)
    files['teacher.json'] = save(out / 'teacher.json', stamp)
    idle()
    model, info = hf.AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(info.values()), 'Model load')
    model.eval().cuda()
    begin = time.monotonic()
    paths = []
    for lo in range(0, len(ids), 32):
        end = min(lo + 32, len(ids))
        sl = slice(edges[lo], edges[end])
        docs_in = data['docs'][sl]
        text = encode(tok, [' ' + docs[k] for k in docs_in])
        lengths = np.array(list(map(len, text)))
        check(lengths.min() > 0, 'Document tokens')
        columns = []
        for blank in (False, True):
            queries = ['' if blank else qs[i] for i in ids[lo:end]]
            prompts = encode(tok, [HEADER + '\n<Query>: ' + q + '\n<Document>:' for q in queries])
            row = np.repeat(np.arange(end - lo), data['lengths'][lo:end])
            sequences = [prefix + prompts[j] + doc[:512] + suffix for j, doc in zip(row, text, strict=True)]
            columns.append(score(model, tok, sequences))
        values = np.column_stack(columns)
        check((np.ptp(values, axis=0) > 0.).all(), 'No variation')
        path = out / f'logits-{lo:04d}.npz'
        with path.open('xb') as f:
            np.savez(f, logits=values, lengths=lengths, docs=docs_in, ids=ids[lo:end])
        files[path.name] = digest(path)
        paths.append(path)
        save(out / f'progress-{end:04d}.json', dict(lock=files['teacher.json'], start=lo, end=end,
                                                  sha=files[path.name], name=path.name))
        if end in (32, 256, len(ids)):
            at = 0
            for shard in paths:
                check(files[shard.name] == digest(shard), 'Prefix hash')
                with np.load(shard, allow_pickle=False) as z:
                    finish = at + len(z['ids'])
                    check(np.array_equal(z['ids'], ids[at:finish]) and
                          np.array_equal(z['docs'], data['docs'][edges[at]:edges[finish]]), 'Prefix')
                    check((len(z['docs']), 2) == z['logits'].shape, 'Logit dimensions')
                    at = finish
            check(at == end, 'Incomplete prefix')
        print('Scored', end, int(edges[end]), 'pairs per arm, seconds', round(time.monotonic() - begin, 2),
              flush=True)
    del model
    torch.cuda.empty_cache()
    blocks, sizes = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            blocks.append(z['logits'])
            sizes.append(z['lengths'])
    x, lengths = np.vstack(blocks), np.concatenate(sizes)
    check(np.isfinite(x).all() and len(x) == len(data['docs']), 'Coverage')
    grades = metrics(x, data['lengths'], data['relevant'], data['total'])
    report = summary(data['baseline'], grades, data['components'])
    report.update(files=files, pool=POOL, config=stamp, pairs=len(lengths), peak=torch.cuda.max_memory_allocated(),
                  truncated=int((lengths > 512).sum()), tokens=np.percentile(lengths, [0, 50, 95, 100]).tolist())
    return report


if __name__ == '__main__':
    run('L2.42a-teacher', experiment, gpu=True)
