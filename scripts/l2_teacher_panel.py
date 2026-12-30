"""Frozen exposure-limited Bengali FIT panel for two offline teachers."""

import hashlib
import json
import os
import socket
import subprocess

import numpy as np
from scipy.optimize import linear_sum_assignment

from l1_encode import check, digest
from l2_bn_supply import load
from l2_evidence_supply import norm
from l2_fiqa_run import CODE, ROOT, parent, save
from l2_sw_supply import article

SEED = 27001
SOURCE = '3cf66887a072be6a926a59173770d7b270689f87abd1724dcdfde713cfcbc089'
PREFIX = 768


def reassigned(text, pages):
    size = np.array(list(map(len, text)))
    keys = [norm(s) for s in text]
    allowed = np.array([[x != y and pages[i].isdisjoint(pages[j])
                         for j, y in enumerate(keys)] for i, x in enumerate(keys)])
    cost = abs(size[:, None] - size)
    i, perm = linear_sum_assignment(np.where(allowed, cost, np.inf))
    check(np.array_equal(i, np.arange(len(text))) and allowed[i, perm].all(), 'Placebo')
    return perm, cost[i, perm]


def panel():
    folder, rec = parent('j6611', SOURCE)
    check(rec['summary']['ready'], 'Supply')
    for name in ('l2_sw_supply.py', 'l2_bn_supply.py', 'l2_evidence_supply.py'):
        check(digest(CODE / name) == rec['code'][name], 'Input code')
    queries, passages, labels = load(folder)
    roles = json.loads((folder / 'roles.json').read_text())
    fit = roles['sets']['fit']
    keep = {i: sorted(roles['keep'][i]) for i in fit}
    sample = [i for i in fit if {labels[i][k] for k in keep[i]} == {0, 1}]
    questions = [queries[i].strip() for i in sample]
    page = [{article(k) for k in keep[i]} for i in sample]
    swap, gap = reassigned(questions, page)
    ids = dict.fromkeys(k for i in sample for k in keep[i])
    local = {k: j for j, k in enumerate(ids)}
    global_id = {k: j for j, k in enumerate(passages) if k in ids}
    rank = {i: j for j, i in enumerate(fit)}
    full = ['\n'.join(passages[k]).strip() for k in ids]
    docs = [t[:PREFIX] for t in full]
    owner, take, y, outside = [], [], [], []
    for j, i in enumerate(sample):
        good = {article(k) for k in keep[i] if labels[i][k]}
        for k in keep[i]:
            owner.append(j)
            take.append(local[k])
            y.append(labels[i][k])
            outside.append(article(k) not in good)
    group = np.unique([norm(s) for s in questions], return_inverse=True)[1]
    arrays = dict(owner=np.asarray(owner), take=np.asarray(take), grade=np.asarray(y), outside=np.asarray(outside),
                  swap=swap, groups=group, qid=np.array([rank[i] for i in sample]),
                  docid=np.array([global_id[k] for k in ids]))
    size = np.bincount(owner)
    pos = np.bincount(owner, weights=y)
    check((len(fit), len(sample), len(set(group)), len(owner), len(ids)) == (979, 531, 529, 3991, 3530),
          'Training population')
    check(int(pos @ (size - pos)) == 5113 and int(pos @ np.bincount(owner, weights=outside)) == 3434
          and (np.bincount(owner, weights=outside) > 0).sum() == 508, 'Pairs')
    fingerprint = hashlib.sha256(json.dumps([sample, list(ids), questions, docs,
                                           {k: v.tolist() for k, v in arrays.items()}],
                                          ensure_ascii=False).encode()).hexdigest()
    info = dict(fingerprint=fingerprint, questions=len(questions), excluded=len(fit) - len(sample),
                edges=len(owner), documents=len(ids), repeated_uses=len(owner) - len(ids),
                clipped=sum(len(t) > PREFIX for t in full), limit=PREFIX, max_gap=int(gap.max()),
                mean_gap=float(gap.mean()), groups=len(set(group)))
    return questions, docs, arrays, info


def prior(name, stage, source, info):
    out = ROOT / 'results' / name
    sha = digest(out / 'receipt.json')
    folder, rec = parent(name, sha)
    check(rec['parent'] == source and rec['stage'] == stage and rec['panel'] == info, 'Previous stage')
    for key, h in rec['code'].items():
        check(digest(CODE / key) == h, 'Model or protocol drift: ' + key)
    return folder, sha, rec


def chunk(out, files, name, **values):
    path = out / name
    with path.open('xb') as f:
        np.savez(f, **values)
    files[name] = digest(path)
    with np.load(path, allow_pickle=False) as z:
        for k, v in values.items():
            np.testing.assert_array_equal(v, z[k])


def offline():
    try:
        with socket.create_connection(('100.116.110.26', 8008), 1.5):
            raise RuntimeError('ClearML reachable: configure before training')
    except OSError:
        print('Local receipts only; ClearML unavailable', flush=True)


def device():
    import torch
    from l12_witness import idle
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '0' and os.environ['HF_HUB_OFFLINE'] == '1', 'Offline GPU0')
    idle()
    jobs = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'], text=True)
    check(not jobs.strip(), 'GPU already in use')
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    check(torch.cuda.mem_get_info()[0] > 21 * 2 ** 30, 'Free VRAM')


def progress(out, files, name, start, end):
    check(digest(out / name) == files[name], 'Chunk mutation')
    record = dict(file=name, sha=files[name], start=int(start), stop=int(end))
    key = name.replace('.npz', '.json')
    files[key] = save(out / key, record)
    print('Verified', name, end, flush=True)
