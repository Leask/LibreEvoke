"""Pinned CPU preflight on authored triples only. Never optimizes weights."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
import transformers

from l2_probe import attach
from l3_coupled import coupled, verify_gradient


SEED = 33011
SLIDE = '370c600e9886afc43ff8026695261e56ecfaa011'
MULTI = 'ef8016025bfd0ea10e44ee27c4038a5852b1018a'
SOURCE = '0714f95b146a0f68405311281399674397c1801fd26d639c5d807a90105ac1f3'
PINS = {
    'model.safetensors': '211a4752e2cf8aaed832ccd52f972f7718377b39730eedaa697bd32184332707',
    'config.json': '14fd2098b9adf0b6f0defc28d0d8042f34b84a3e5232ca1cd2ac698a3bd7c07d',
    'tokenizer_config.json': '5f2ee69f7e50922412aa35ea6137566f3483c869b5fb16e4e8dbb542f98932f5',
    'tokenizer.json': '33b6ce1724e107a3298219a322b4c963fcfcb9c8661bd1f30189bdd0d36c4669',
}
TRIPLES = (
    ('Which route reaches the harbour before the library?',
     'The blue tram goes from the station to the harbour and then to the library.',
     'The green tram goes from the station to the library and then to the harbour.'),
    ('屋頂的雨水如何先進北池再流到南池？',
     '屋頂排水管先把雨水送入北池，水位超過標線才會流向南池。',
     '屋頂排水管先把雨水送入南池，水位超過標線才會流向北池。'),
    ('How can a notebook display a plot without a network connection?',
     'The plotting notebook stores all chart scripts locally and works offline.',
     'This notebook loads the chart scripts from a remote server each time.'),
    ('哪種票能在週末帶單車上船？',
     '渡輪週末允許持藍票的乘客攜帶自行車，平日不限票種。',
     '渡輪平日允許持藍票的乘客攜帶自行車，週末禁止攜車上船。'),
    ('Which ink survives water but fades under sunlight?',
     'The violet sample stayed visible after washing but lost colour in direct sun.',
     'The red sample stayed visible in direct sun but lost colour after washing.'),
    ('停電後如何找回最後未保存的草稿？',
     '文字編輯器重啟後可從本機自動備份目錄恢復斷電前的草稿。',
     '文字編輯器會在正常退出時清理已經保存過的舊草稿。'),
    ('Where was the winter concert moved after the roof repair began?',
     'Work on the roof led the organizers to move the winter concert to the town hall.',
     'The winter concert stayed at the theatre since the roof repair was postponed.'),
    ('蜂鳥如何在空中保持原地不動？',
     '蜂鳥快速變換雙翼的角度，在向前和向後揮動時都產生升力以懸停。',
     '蜂鳥為了長距離遷徙而增加體重，在順風時可以飛得更遠。'),
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    check(path.is_file() and path.resolve() == path, 'invalid model file')
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_model(root):
    path = root / 'L2/models/mSlideOn' / MULTI
    source = root / 'L1/models/lightonai/SlideOn' / SLIDE / 'modeling_slideon.py'
    check(digest(source) == SOURCE, 'model source')
    check({p.name for p in path.iterdir()} == set(PINS), 'model inventory')
    check(all(digest(path / k) == h for k, h in PINS.items()), 'model inputs')
    spec = importlib.util.spec_from_file_location('modeling_slideon', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model, info = module.SlideOnModel.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True, dtype='auto',
        attn_implementation='sdpa', output_loading_info=True)
    check(not any(info.values()), 'load mismatch')
    check(model.settings['token_k'] == 32 and not model.config.skip_token_ids, 'token gate')
    check(model.head.lift.weight.dtype == torch.float32, 'head dtype')
    tok = transformers.AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False)
    tok.pad_token_id = tok.mask_token_id
    check(tok.padding_side == 'right' and (tok.bos_token_id, tok.eos_token_id,
          tok.pad_token_id) == (2, 1, 4), 'tokenizer')
    return model.eval().requires_grad_(False), tok


def embeddings(model, tok, triple):
    parts = []
    for role, texts, marker in [('query', triple[:1], 256000),
                                ('document', triple[1:], 256001)]:
        check(not model.settings['prompts'][role], 'unexpected prompt')
        check(model.settings.get(role + '_max_active_dims') is None, 'premature cut')
        tag = model.config.tokenizer_settings[role + '_prefix']
        check(tok.convert_tokens_to_ids(tag) == marker, 'role id')
        batch = tok(list(texts), padding=True, truncation=True, max_length=511, return_tensors='pt')
        for key, x in list(batch.items()):
            code = marker if key == 'input_ids' else int(key == 'attention_mask')
            mid = torch.full_like(x[:, :1], code)
            batch[key] = torch.cat([x[:, :1], mid, x[:, 1:]], dim=1)
        parts.append(model(**batch, task=role)['sentence_embedding'])
    return torch.cat(parts)


def measure(rows, params, index):
    out = coupled(rows, [.125 * (-1) ** index, 0.])
    compact = out['compact'].detach().numpy()
    donors = []
    for i, x in enumerate(rows.detach().numpy()):
        order = np.argsort(-x, kind='stable')[:64 if i == 0 else 192]
        donors.append(int(order[-1]))
        ref = np.zeros_like(x)
        ref[order] = x[order]
        check(np.array_equal(ref, compact[i]), 'compact parity')
    active = out['allowed']
    delta = {k: v.mean() for k, v in out['delta'].items()}
    mixed = delta['joint'] - delta['additive']
    hard, = torch.autograd.grad(out['direct'], rows, retain_graph=True)
    check(not hard[:, out['keys']].T[active].any(), 'hard leak')
    norms, collisions = {}, {}
    for key, term in [('joint', delta['joint']), ('mixed', mixed)]:
        pooled, dp, wo, lift = torch.autograd.grad(
            term, (rows, out['probability'], *params), retain_graph=(key == 'joint'))
        check(all(t.isfinite().all() for t in (pooled, wo, lift)), 'nonfinite derivative')
        reserve, collisions[key] = verify_gradient(rows, out, donors, pooled, dp)
        norms[key] = [t.double().norm().item() for t in (reserve[:, 0], reserve[:, 1:], wo, lift)]
    arm = out['alternatives']
    diff = (arm['joint'] - arm['additive']).diff(dim=-1).squeeze(-1)
    possible = ((diff != 0) & (out['mass'] > 0)).any(dim=0)
    return dict(number=index + 1, eligible=int(active[:, 0].sum()),
                bilateral_docs=int(active.all(dim=1).sum()), margin=int(possible.sum()),
                direct=out['direct'].item(), delta={k: v.item() for k, v in delta.items()},
                norms=norms, collisions=collisions)


def main():
    started = time.monotonic()
    root = Path(os.environ['LIB_ROOT'])
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1'
          and os.environ.get('HF_HUB_OFFLINE') == '1'
          and os.environ.get('HF_DATASETS_OFFLINE') == '1'
          and not torch.cuda.is_initialized(), 'offline CPU only')
    check(len(os.sched_getaffinity(0)) == torch.get_num_threads() == 1,
          'single-core process required')
    check(str(torch.__version__) == '2.9.1+cu128'
          and transformers.__version__ == '5.11.0', 'stack')
    model, tok = load_model(root)
    with torch.no_grad():
        first = [embeddings(model, tok, triple) for triple in TRIPLES[:2]]
    torch.manual_seed(SEED)
    blocks = attach(model)
    params = [block.up.weight for block in blocks]
    check(sum(p.numel() for p in blocks.parameters()) == 11264, 'adapter width')
    records = []
    for index, triple in enumerate(TRIPLES):
        rows = embeddings(model, tok, triple)
        if index < 2:
            check(torch.equal(rows.detach(), first[index]), 'initialization drift')
        records.append(measure(rows, params, index))
        check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss <= 8 * 1024**2, 'peak RSS')
        check(not torch.cuda.is_initialized()
              and all(not p.detach().count_nonzero() for p in params),
              'unexpected CUDA or parameter change')
        if index == 1:
            print('smoke: two initial identity checks passed', flush=True)
    hits = sum(all(v > 0 for v in r['norms']['mixed']) for r in records)
    stats = resource.getrusage(resource.RUSAGE_SELF)
    result = dict(seed=SEED, records=records, active=hits,
                  cpu=stats.ru_utime + stats.ru_stime, peak_kib=stats.ru_maxrss,
                  elapsed=time.monotonic() - started)
    print(json.dumps(result, allow_nan=False, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
