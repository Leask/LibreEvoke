"""Replay preflight on two authored questions only. No optimizer or retrieval."""

from array import array
import os
from pathlib import Path
import sys

import torch
import transformers

from l2_probe import attach
from l3_blind_inputs import present
from l3_coupled_probe import SEED, TRIPLES, check, load_model
from l3_slate_check import compare, direct, timed
from l3_slate_replay import replay
from l3_visibility import ROLES, payload, raw_inputs, witness


EXTRA = (
    ('Take the yellow bus to the harbour and continue to the library.',
     'Take the yellow bus to the library and continue to the harbour.',
     'I planted twelve roses along the south fence.'),
    ('雨落屋頂，由水管引入北池，最後進入南池。',
     '雨落屋頂，由水管引入南池，最後進入北池。',
     '庭院裡的山茶花在冬天盛開。'),
)


def tokens(raw, role):
    ids = array('I')
    ids.frombytes(raw)
    check(sys.byteorder == 'little' and ids.itemsize == 4 and 3 <= len(ids) <= 512
          and list(ids[:2]) == [2, ROLES[role]] and ids[-1] == 1, 'token format')
    return ids


def public(tok, i, hidden_flip=False, both=False):
    question, first, second = TRIPLES[i]
    texts = [first, second, *EXTRA[i]]
    data = []
    for role, items in [('query', [question]), ('document', texts)]:
        raw = raw_inputs(tok, items)
        witness(tok, items, role, raw)
        data.extend(payload(ids, role) for ids in raw)
    # Fixed synthetic presentation. Find the hidden pair by *content*
    # order, never by looking at the learner's gradient or scores.
    tape = (bool(i), True, False)
    pairs = [tuple(sorted(data[1:3])), tuple(sorted(data[3:5]))]
    hidden = sorted(range(2), key=pairs.__getitem__, reverse=tape[0])[1]
    signs = [1, 1]
    if hidden_flip:
        signs[hidden] *= -1
    return present(data[0], tuple(data[1:]), tuple(signs), tape, (True, both))


def lexical(view):
    q = set(tokens(view.query, 'query')[2:-1])
    offsets = [len(q.intersection(tokens(raw, 'document')[2:-1])) / 8
               for raw in view.documents]
    return torch.tensor(offsets, dtype=torch.double)


def measure(i, tok, encode, params):
    one = public(tok, i)
    flipped = public(tok, i, hidden_flip=True)
    both = public(tok, i, both=True)
    check(flipped == one and both[:2] == one[:2]
          and one.directions == (both.directions[0], 0), 'exposure')
    ref, full = timed(direct, encode, one, lexical(one), params)
    cache, short = timed(replay, encode, one, lexical(one), params)
    check((full['calls'], full['graphs'], short['calls'], short['graphs']) == (6, 6, 12, 1),
          'activation lifetime')
    check(full['ref_bytes'] == short['ref_bytes'], 'different encoder graphs')
    errors = compare(ref, cache, 1e-5)
    norms = [float(g.double().norm()) for g in cache.gradients]
    check(norms[1] > 0 and norms[3] > 0 and norms[0] == norms[2] == 0, 'adapter initialization')
    hidden = replay(flipped, lexical(flipped), encode, params)
    same = compare(cache, hidden, 0)
    check(not any(same.values()), 'hidden direction leak')
    visible = replay(both, lexical(both), encode, params)
    change = max(float((a - b).abs().max())
                 for a, b in zip(cache.gradients, visible.gradients, strict=True))
    counts = [p.keys.numel() for p in cache.postings]
    return dict(case=i + 1, counts=counts, cache_bytes=sum(
        x.element_size() * x.numel() for p in cache.postings for x in p),
        full=full, replay=short, gradients=norms, errors=errors,
        hidden=same, visible_max_absolute=change)


def probe(root):
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1'
          and os.environ.get('HF_HUB_OFFLINE') == '1' and not torch.cuda.is_initialized()
          and len(os.sched_getaffinity(0)) == torch.get_num_threads() == 1, 'offline CPU')
    check(str(torch.__version__) == '2.9.1+cu128' and transformers.__version__ == '5.11.0',
          'stack')
    model, tok = load_model(Path(root))
    for role in ROLES:
        check(not model.settings['prompts'][role]
              and model.settings.get(role + '_max_active_dims') is None, 'role')
        tag = model.config.tokenizer_settings[role + '_prefix']
        check(tok.convert_tokens_to_ids(tag) == ROLES[role], 'role marker')
    torch.manual_seed(SEED)
    blocks = attach(model).eval()
    params = tuple(p for block in blocks for p in (block.down.weight, block.up.weight))
    check(sum(p.numel() for p in params) == 11264, 'parameter layout')
    initial = [p.detach().clone() for p in params]

    def encode(role, raw):
        ids = torch.tensor([list(tokens(raw, role))], dtype=torch.long)
        check(not model.training and not blocks.training, 'evaluation mode')
        row = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                    task=role)['sentence_embedding'][0]
        check(row.dtype == torch.float32 and torch.equal(row, row.half().float()), 'pooled precision')
        return row

    cases = [measure(i, tok, encode, params) for i in range(2)]
    check(max(c['visible_max_absolute'] for c in cases) > 0, 'no disclosure signal')
    check(not torch.cuda.is_initialized() and all(p.grad is None and torch.equal(x, p)
          for x, p in zip(initial, params, strict=True)), 'unexpected update')
    return dict(cases=cases, seed=SEED, transformers=transformers.__version__)
