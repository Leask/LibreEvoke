"""Verified mSlideOn pass for a corpus with cross-article supervision."""

from contextlib import chdir
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_antique_encode import BUDGET, LIMIT, batches, bounds
from l2_fiqa_run import OLD, PINS, ROOT, cos, matrix, parent, run, save
import l2_sw_supply as supply


def prepare():
    src = ROOT / 'results/j6501'
    pin = json.loads((src / 'done.json').read_text())['receipt']
    root, result = parent('j6501', pin)
    check(result['summary']['ready'] and result['stage'] == 'L2.65a-article-supervision', 'No clearance')
    check(digest(Path(supply.__file__)) == result['code']['l2_sw_supply.py'], 'Code drift')
    questions, docs, labels = supply.load(root)
    roles = json.loads((root / 'roles.json').read_text())
    check(roles == supply.split(questions, docs, labels) and supply.inventory(roles, labels) == result['summary'],
          'Identity drift')
    return pin, questions, docs, roles


def marked(tok, texts, marker):
    import torch

    batch = tok(texts, padding=True, truncation=True, max_length=LIMIT - 1, return_tensors='pt')
    for k, x in list(batch.items()):
        code = marker if k == 'input_ids' else int(k == 'attention_mask')
        batch[k] = torch.cat([x[:, :1], torch.full_like(x[:, :1], code), x[:, 1:]], dim=1)
    check(batch.input_ids.numel() <= 8192, 'Batch size')
    return batch.to('cuda')


def quantize(x, budget):
    y = cut(x, budget)
    y.data = y.data.astype('f2').astype('f4')
    check(np.isfinite(y.data).all() and (y.data > 0.).all(), 'FP16 range')
    return y


def block(model, tok, role, texts):
    check(not model.settings['prompts'][role] and tok.padding_side == 'right', 'Tokenizer protocol')
    marker = tok.convert_tokens_to_ids(model.config.tokenizer_settings[role + '_prefix'])
    check(marker is not None and marker != tok.unk_token_id, 'Unknown marker')
    lengths = 1 + np.array(list(map(len, tok(texts, truncation=False, padding=False).input_ids)))
    pieces, rows = [], []
    for ix in batches(lengths.clip(max=LIMIT)):
        data = marked(tok, [texts[j] for j in ix], marker)
        z = model(**data, task=role)['sentence_embedding']
        r, c = z.nonzero(as_tuple=True)
        a = sparse.csr_matrix((z[r, c].float().cpu().numpy(), (r.cpu().numpy(), c.cpu().numpy())),
                              shape=tuple(z.shape))
        pieces.append(quantize(a, BUDGET[role]))
        rows.extend(ix)
    x = sparse.vstack(pieces, format='csr')[np.argsort(rows)]
    check(x.shape == (len(texts), 32768) and np.diff(x.indptr).min() > 0 and x.has_canonical_format,
          'Coverage')
    check(np.isfinite(x.data).all() and x.data.min() > 0. and np.array_equal(x.data.astype('f2'), x.data),
          'Values')
    return x, lengths, marker


def witness(model, tok, role, rows, first, length, marker):
    import l2_screen as original

    ids = np.flatnonzero(length <= LIMIT)[:2]
    check(len(ids) == 2, 'Reference length')
    baseline = []
    for i in ids:
        text = [rows[i]]
        ref = original.tokens(model, tok, text, role)
        batch = marked(tok, text, marker)
        for key in ref:
            np.testing.assert_array_equal(ref[key].cpu().numpy(), batch[key].cpu().numpy())
        baseline.append(original.encode(model, tok, text, role))
    x = quantize(sparse.vstack(baseline), BUDGET[role])
    value = cos(x, first[ids])
    check(value >= .98, 'Reference mismatch')
    return value


def encode(out, model, tok, role, texts, files):
    ticks = bounds(len(texts))
    start = time.monotonic()
    nnz = truncated = tokens = 0
    for a, b in zip(ticks[:-1], ticks[1:], strict=True):
        x, length, marker = block(model, tok, role, texts[a:b])
        if not a:
            similarity = witness(model, tok, role, texts[:b], x, length, marker)
        path = out / f'{role}-{a:06d}.npz'
        files[path.name] = matrix(path, x)
        check((sparse.load_npz(path) != x).nnz == 0, 'Reload')
        save(out / f'{role}-{a:06d}.json', dict(start=a, stop=b, sha=files[path.name]))
        tokens += int(np.minimum(length, LIMIT).sum())
        nnz += int(x.nnz)
        truncated += int((length > LIMIT).sum())
        if b <= 4096 or b % 32768 == 0 or b == len(texts):
            print(role, b, 'tokens', tokens, 'seconds', round(time.monotonic() - start, 1), flush=True)
    return dict(rows=len(texts), seconds=time.monotonic() - start, tokens=tokens, nnz=nnz,
                truncated=truncated, reference=similarity, marker=marker)


def experiment(out, inputs=prepare):
    pin, questions, docs, roles = inputs()
    import torch
    import l12_witness
    import l2_screen as original

    check(digest(Path(l12_witness.__file__)) == PINS['l12_witness'], 'Loader drift')
    check(original.MULTI == 'ef8016025bfd0ea10e44ee27c4038a5852b1018a', 'Model identity')
    l12_witness.idle()
    torch.set_num_threads(1)
    torch.manual_seed(26501)
    torch.backends.cuda.matmul.allow_tf32 = False
    with chdir(OLD / 'code'):
        english, _ = l12_witness.load_model()
        del english
        torch.cuda.empty_cache()
    model, tok = original.multilingual()
    ids = roles['sets']['fit'] + roles['sets']['readout']
    qs = [questions[i].strip() for i in ids]
    articles = [(title + '\n' + body).strip() for title, body in docs.values()]
    files = {}
    with torch.no_grad():
        q = encode(out, model, tok, 'query', qs, files)
        d = encode(out, model, tok, 'document', articles, files)
    check(all(digest(out / k) == h for k, h in files.items()), 'Seal')
    return dict(files=files, parent=pin, model=original.MULTI, query=q, document=d,
                parameter_dtype=str(next(model.parameters()).dtype), index_dtype='float16', model_seed=26501,
                summary=dict(q=q['rows'], d=d['rows'], peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    run('L2.65b-swahili-encoding', experiment, gpu=True)
