"""L4.0b offline teacher diagnostic. No evaluation questions."""

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from l4_panel import fit, pairs, win
from l4_run import BASE, ROOT, check, save, sha, verify
from l4_wikiqa import stable


REV = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
PINS = {
    'config.json': '39784456e9de7a06590f8a4a38760ac1fb38d65e',
    'merges.txt': '31349551d90c7606f325fe0f11bbb8bd5fa0d7c7',
    'model.safetensors': '27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b',
    'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'tokenizer_config.json': '7345216a0785dc7086e8c245b2a9d3896ce2b756',
    'vocab.json': '4783fe10ac3adce15ac8f358ef5462739852c569'
}
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements '
          'based on the Query and the Instruct provided. Note that the answer can '
          'only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
TASK = 'Given a web search query, retrieve relevant passages that answer the query'


def validate(folder, pins, cache_revision=None):
    files = {p.name for p in folder.iterdir() if p.name not in ('LICENSE', 'README.md')}
    if cache_revision and '.cache' in files:
        cache = folder / '.cache'
        check(cache.is_dir() and not cache.is_symlink(), 'Cache directory')
        allowed = {'CACHEDIR.TAG', '.gitignore', 'trees/' + cache_revision + '.json'}
        for path in cache.rglob('*'):
            check(not path.is_symlink(), 'Cache symlink')
            if path.is_dir():
                continue
            rel = path.relative_to(cache / 'huggingface')
            check(str(rel) in allowed or (rel.parts[0] == 'download'
                                         and rel.suffix in ('.lock', '.metadata')),
                  'Unexpected cache file')
        files.remove('.cache')
    check(files == set(pins), 'File inventory')
    for name, pin in pins.items():
        path = folder / name
        check(path.is_file() and path.resolve() == path, 'Model path')
        if len(pin) == 64:
            check(sha(path) == pin, 'Model checksum')
        else:
            raw = path.read_bytes()
            check(hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest() == pin, 'Git object')


def logits(tasks, *, instruction=TASK):
    base = BASE / 'L1/models/Qwen/Qwen3-Reranker-0.6B' / REV
    validate(base, PINS)
    return offline_logits(tasks, instruction, base, 32)


def offline_logits(tasks, instruction, base, batch_size):
    """Use a locally verified snapshot with a common prompt and scoring rule."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(base, padding_side='left', **opts)
    model, info = AutoModelForCausalLM.from_pretrained(
        base, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(info.values()), 'Teacher weights')
    model.eval().requires_grad_(False).cuda()
    yes, no = [tok.convert_tokens_to_ids(k) for k in ('yes', 'no')]
    check(yes != no and all(tok.encode(k, add_special_tokens=False) == [v]
                             for k, v in [('yes', yes), ('no', no)]), 'Answer tokens')
    prefix, suffix = [tok.encode(t, add_special_tokens=False) for t in (PREFIX, SUFFIX)]
    body = [f'<Instruct>: {instruction}\n<Query>: {q}\n<Document>: {d}' for q, d in tasks]
    ids = tok(body, add_special_tokens=False, padding=False,
              truncation=False, return_attention_mask=False).input_ids
    seq = [prefix + x + suffix for x in ids]
    order = np.argsort([len(x) for x in seq], kind='stable')
    scores = np.full(len(tasks), np.nan)
    check(len(seq[order[-1]]) <= 2048, 'Context')
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(seq), batch_size):
            group = order[i:i + batch_size]
            batch = tok.pad({'input_ids': [seq[k] for k in group]},
                            return_tensors='pt', padding=True).to('cuda')
            pred = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            scores[group] = (pred[:, yes] - pred[:, no]).cpu().numpy()
            if not i % 512:
                print('pairs', i, len(tasks), round(time.monotonic() - start, 2))
    check(np.isfinite(scores).all() and scores.std() > 0, 'Teacher collapse')
    return scores, dict(tokens=sum(map(len, seq)), peak=torch.cuda.max_memory_allocated(),
                        max_length=len(seq[order[-1]]))


def interval(diff):
    x = np.asarray(diff, float)
    idx = np.random.default_rng(41001).integers(len(x), size=(10000, len(x)))
    lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
    return [float(x.mean()), float(lo), float(hi)]


def summarize(panel, slates, teacher, frozen):
    gains, controls = [], []
    better = worse = same = harmed = 0
    for i, item in enumerate(panel):
        indices = {j: n for n, j in enumerate(slates[i])}
        diffs, wins = [], []
        for j, k in pairs(item):
            f = win(frozen[i, j], frozen[i, k], j, k)
            scores = teacher[i]
            t, blank, other = [int(win(r[indices[j]], r[indices[k]], j, k)) for r in scores]
            diffs.append([t - int(f), t - blank, t - other])
            wins.append(f)
            better += int(t > f)
            worse += int(t < f)
            same += int(t == f)
        if diffs:
            gains.append(np.mean(diffs, axis=0))
            harmed += int(all(wins) and min(v[0] for v in diffs) < 0)
        else:
            gains.append(np.zeros(3))
        if not any(max(m['labels']) for m in item['marks'].values()):
            controls.append(max(teacher[i][0][indices[int(j)]] for j in item['marks']))
    d = np.asarray(gains[:len(panel) - len(controls)])
    res = {name: interval(x) for name, x in zip(('F', 'blank', 'rotated'), d.T, strict=True)}
    return dict(true_minus=res, allow=all(x[1] > 0 for x in res.values()),
                improved=better, broken=worse, unchanged=same, harmed_perfect=harmed,
                null_max_median=float(np.median(controls)) if controls else None)


def main(out, name, pin):
    src = verify(ROOT / 'runs' / name, pin)
    docs, mask, panel = fit()
    slates = json.loads((src / 'slates.json').read_text())
    with np.load(src / 'scores.npz', allow_pickle=False) as data:
        frozen = data['frozen']
    tasks = []
    for i, (row, slate) in enumerate(zip(panel, slates, strict=True)):
        check(mask[slate].all() and set(map(int, row['marks'])) <= set(slate), 'Candidate leak')
        other = panel[(i + 1) % len(panel)]['query']
        check(other != row['query'], 'Misaligned control')
        for text in (row['query'], '', other):
            tasks.extend((text, docs[j]) for j in slate)
    values, meta = logits(tasks)
    blocks = np.split(values, 3 * np.cumsum(list(map(len, slates)))[:-1])
    teacher = [x.reshape(3, -1) for x in blocks]
    result = summarize(panel, slates, teacher, frozen)
    np.save(out / 'scores.npy', values, allow_pickle=False)
    summary = dict(teacher=REV, tasks=len(tasks), meta=meta, result=result)
    save(out / 'summary.json', summary)
    print(stable(summary))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
