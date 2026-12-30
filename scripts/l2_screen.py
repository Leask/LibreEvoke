"""Locked L2 TRAIN screen on Rio. See designs/l2-series.md."""

import argparse
from collections import defaultdict
import fcntl
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
import torch
import transformers as hf

from l1_encode import MODELS, check, digest
from l11_encode import verify
from l11_metrics import cut
from l12_witness import idle, load_model
from l13_data import SHA
import l14_teacher as ce
from l2_metrics import describe, summarize

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OLD = ROOT.parent / 'L1'
ROSTER = OLD / 'freshslates-v1244'
LOCK = 'a7264040a79c51e46d23dfbcc046203a30b6af9a0e256cc9dc7700cf0e633565'
MULTI = 'ef8016025bfd0ea10e44ee27c4038a5852b1018a'
FILES = {
    'config.json': 'c8bdfa5e11a025ec1f52f2ada778e2490774b6ab',
    'tokenizer_config.json': 'addc3ddeb25f38d0f45d797cb25aab4f442ec67d',
    'model.safetensors': '211a4752e2cf8aaed832ccd52f972f7718377b39730eedaa697bd32184332707',
    'tokenizer.json': '33b6ce1724e107a3298219a322b4c963fcfcb9c8661bd1f30189bdd0d36c4669',
}
STAGES = (32, 256, 2048)
MARKETS = ('es', 'jp')


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, indent=2)
        f.write('\n')


def setup():
    path = ROSTER / 'results/fit.json'
    check(digest(path) == LOCK, 'Source receipt')
    src = json.loads(path.read_text())['scores']
    check(src['passed'], 'Roster not ready')
    for key in SHA:
        check(digest(raw(key)) == SHA[key], 'Raw ' + key)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for name, module in list(sys.modules.items()):
        if name.startswith('l1') and hasattr(module, '__file__'):
            p = Path(module.__file__).resolve()
            check(p.is_relative_to(OLD), 'Import source')
            code[p.name] = digest(p)
    return dict(code=code, roster=LOCK, rows=src['hashes'], source=SHA,
                multi=MULTI, english=MODELS['slideon']['revision'], qwen=ce.REV,
                torch=torch.__version__, transformers=hf.__version__,
                numpy=np.__version__, gpu=torch.cuda.get_device_name(0))


def raw(key):
    return OLD / 'select-v13/data' / f'shopping_queries_dataset_{key}.parquet'


def panel(loc, n, lock):
    path = ROSTER / 'data' / (loc + '.json')
    check(digest(path) == lock['rows'][loc], 'Changed roster')
    src = json.loads(path.read_text())
    rows, labels = src['rows'][:n], src['grades'][:n]
    qs = [q for q, _, _ in rows]
    ds = [d for _, _, items in rows for d, _ in items]
    length = np.array([len(items) for _, _, items in rows])
    grades = np.array(['ICSE'.index(c) for c in ''.join(labels)])
    check(len(qs) == n == len(set(qs)) and len(set(ds)) == len(ds), 'Roster IDs')
    check([len(s) for s in labels] == length.tolist(), 'Graded rows')
    where = [('product_locale', '=', loc)]
    table = pq.read_table(raw('examples'), columns=['query_id', 'query', 'product_id',
                                                      'esci_label'], use_threads=False,
                          filters=where + [('split', '=', 'train'), ('query_id', 'in', qs)])
    queries, known = {}, {}
    for q, text, d, label in zip(*table.to_pydict().values(), strict=True):
        check(queries.setdefault(q, text) == text, 'Ambiguous query')
        check(known.setdefault((q, d), label) == label, 'Contradictory grade')
    for (q, _, items), g in zip(rows, labels, strict=True):
        check(''.join(known[q, d] for d, _ in items) == g, 'Raw grade alignment')
    table = pq.read_table(raw('products'), columns=['product_id', 'product_title'],
                          use_threads=False, filters=where + [('product_id', 'in', ds)])
    titles = dict(zip(*table.to_pydict().values(), strict=True))
    check(len(table) == len(ds) and set(ds) == set(titles), 'Missing document')
    return [queries[q] for q in qs], [titles[d][:500] for d in ds], length, grades


def multilingual():
    # Reuse only the verified English checkpoint's identical local implementation.
    path = ROOT / 'models/mSlideOn' / MULTI
    verify(path, dict(files=FILES))
    cls = sys.modules['modeling_slideon'].SlideOnModel
    model, state = cls.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True, dtype='auto',
        attn_implementation='sdpa', output_loading_info=True)
    check(not any(state.values()), 'Multilingual model mismatch')
    tok = hf.AutoTokenizer.from_pretrained(str(path), local_files_only=True,
                                          trust_remote_code=False)
    tok.pad_token_id = tok.mask_token_id
    return model.eval().cuda(), tok


def tokens(model, tok, texts, role):
    settings = model.config.tokenizer_settings
    prefix = settings[role + '_prefix']
    batch = tok([(model.settings['prompts'][role] + t).strip() for t in texts],
                padding=True, truncation=False, return_tensors='pt')
    if prefix:
        marker = tok.convert_tokens_to_ids(prefix)
        check(marker is not None and marker != tok.unk_token_id, 'Unknown role')
        for key, x in list(batch.items()):
            code = marker if key == 'input_ids' else int(key == 'attention_mask')
            batch[key] = torch.cat((x[:, :1], torch.full_like(x[:, :1], code),
                                    x[:, 1:]), dim=1)
    check(batch.input_ids.shape[1] <= model.settings[role + '_length'], 'Length')
    return batch.to('cuda')


def encode(model, tok, texts, role):
    chunks = []
    for start in range(0, len(texts), 16):
        batch = tokens(model, tok, texts[start:start + 16], role)
        x = model(**batch, task=role)['sentence_embedding']
        chunks.append(sparse.csr_matrix(x.float().cpu().numpy()))
    return sparse.vstack(chunks, format='csr')


def reranker():
    folder = OLD / 'models/Qwen/Qwen3-Reranker-0.6B' / ce.REV
    ce.verify(folder)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tok = hf.AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    model, state = hf.AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(state.values()), 'Teacher model mismatch')
    return model.eval().cuda(), tok


def score(model, tok, queries, docs):
    yes, no = [tok.convert_tokens_to_ids(k) for k in ('yes', 'no')]
    check(yes != no and all(tok.encode(k, add_special_tokens=False) == [v]
                            for k, v in [('yes', yes), ('no', no)]), 'Answer tokens')
    prefix, suffix = [tok.encode(s, add_special_tokens=False)
                      for s in (ce.PREFIX, ce.SUFFIX)]
    pairs = [ce.prompt(q, d) for q, d in zip(queries, docs, strict=True)]
    ids = tok(pairs, add_special_tokens=False, padding=False, truncation=False,
              return_attention_mask=False).input_ids
    seq = [prefix + t + suffix for t in ids]
    order = np.argsort(list(map(len, seq)), kind='stable')
    check(len(seq[order[-1]]) < 2048, 'Unexpected teacher input')
    out = np.empty(len(docs), np.float32)
    for i in range(0, len(seq), 32):
        idx = order[i:i + 32]
        batch = tok.pad({'input_ids': [seq[k] for k in idx]},
                        return_tensors='pt', padding=True).to('cuda')
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        out[idx] = (logits[:, yes] - logits[:, no]).cpu().numpy()
    check(np.isfinite(out).all(), 'Teacher logits')
    return out


def english():
    from contextlib import chdir
    with chdir(OLD / 'code'):
        return load_model()


def previous(stage, loc, name, values, directory):
    if stage == STAGES[0]:
        return
    last = STAGES[STAGES.index(stage) - 1]
    path = directory / str(last) / (loc + '.npz')
    with np.load(path, allow_pickle=False) as old:
        ref = old[name]
        check(np.array_equal(ref, values[:len(ref)]), 'Prefix drift ' + name)


@torch.inference_mode()
def stage(n, lock, directory):
    start = time.monotonic()
    out = directory / str(n)
    out.mkdir()
    panels = {m: panel(m, n, lock) for m in MARKETS}
    results = {m: {} for m in MARKETS}
    stats = defaultdict(dict)
    torch.cuda.reset_peak_memory_stats()
    for name, loader in [('english', english), ('multi', multilingual),
                         ('teacher', reranker)]:
        model, tok = loader()
        for loc, (queries, docs, length, grades) in panels.items():
            values = results[loc]
            for i in range(0, n, 32):
                a, b = int(length[:i].sum()), int(length[:i + 32].sum())
                qs, ds, size = queries[i:i + 32], docs[a:b], length[i:i + 32]
                if name == 'teacher':
                    expanded = [q for q, count in zip(qs, size) for _ in range(count)]
                    for k, texts in [('teacher', expanded), ('blank', [''] * len(ds))]:
                        values.setdefault(k, []).append(score(model, tok, texts, ds))
                else:
                    for role, texts in [('query', qs), ('document', ds)]:
                        key = name + '_' + role
                        values.setdefault(key, []).append(encode(model, tok, texts, role))
                if i % 256 == 0:
                    print(n, name, loc, i + 32, round(time.monotonic() - start, 1))
            if name != 'teacher':
                q, d = [sparse.vstack(values.pop(name + '_' + role), format='csr')
                        for role in ('query', 'document')]
                for key, x, y in [(name + '_native', q, d), (name, cut(q, 64), cut(d, 384))]:
                    values[key], stats[loc][key] = describe(x, y, length)
                    previous(n, loc, key, values[key], directory)
            else:
                for key in ('teacher', 'blank'):
                    values[key] = np.concatenate(values[key])
                    previous(n, loc, key, values[key], directory)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    report = {}
    for loc, (_, _, length, grades) in panels.items():
        metrics = summarize(results[loc], grades, length)
        path = out / (loc + '.npz')
        with path.open('xb') as stream:
            np.savez(stream, **results[loc], length=length, grade=grades)
        report[loc] = dict(**metrics, costs=stats[loc], sha=digest(path))
        print('TRAIN', n, loc, metrics['informative'], metrics['scores'])
    passed = n != 256 or min(v['informative'] for v in report.values()) >= 128
    save(out / 'receipt.json', dict(
        n=n, passed=passed, markets=report, elapsed=time.monotonic() - start,
        peak_bytes=torch.cuda.max_memory_allocated(), lock=digest(directory / 'lock.json')))
    check(passed, 'Insufficient informative lists')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=str)
    parser.add_argument('--limit', type=int, choices=STAGES, default=2048)
    args = parser.parse_args()
    check(args.run.isalnum(), 'Invalid run ID')
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU binding')
    guard = (ROOT / 'gpu0.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    directory = ROOT / 'results' / args.run
    directory.mkdir()
    try:
        idle()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        lock = setup()
        save(directory / 'lock.json', lock)
        for n in STAGES:
            if n > args.limit:
                break
            stage(n, lock, directory)
        save(directory / 'done.json', dict(end=args.limit, status='diagnostic'))
    except BaseException:
        save(directory / 'failure.json', dict(trace=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
