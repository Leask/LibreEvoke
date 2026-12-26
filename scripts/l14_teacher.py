"""Offline title cross-encoder, never a feature in the scoring model."""

import hashlib
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest, write_json
from l12_witness import idle
from l14_data import DATA, OUT, base, bounds, inputs

REV = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
FILES = {
    'config.json': '39784456e9de7a06590f8a4a38760ac1fb38d65e',
    'merges.txt': '31349551d90c7606f325fe0f11bbb8bd5fa0d7c7',
    'model.safetensors': '27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b',
    'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'tokenizer_config.json': '7345216a0785dc7086e8c245b2a9d3896ce2b756',
    'vocab.json': '4783fe10ac3adce15ac8f358ef5462739852c569'
}

PREFIX = ('<|im_start|>system\nDecide if the document satisfies the query according '
          'to the instruction. Answer only "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
INSTRUCTION = ('Retrieve products that match the shopping query, including '
               'the product type and any explicitly requested attributes.')


def prompt(q, d):
    return f'<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {d}'


def verify(folder):
    check({p.name for p in folder.iterdir()} == set(FILES), 'Unexpected file')
    for name, expected in FILES.items():
        f = folder / name
        check(not f.is_symlink(), name)
        if len(expected) == 64:
            actual = digest(f)
        else:
            raw = f.read_bytes()
            actual = hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest()
        check(actual == expected, name)


def run():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    idle()
    folder = (Path('../models/Qwen/Qwen3-Reranker-0.6B') / REV).resolve()
    verify(folder)
    ids = base('eval')['ids']
    db = inputs()
    rows = list(bounds('eval'))
    pairs = [prompt(db['q'][rows[i]], db['d'][j]) for i, doc in enumerate(ids)
             for j in doc if j >= 0]
    bind(OUT / 'teacher-bind.json', dict(revision=REV, files=FILES,
                                         slate=digest(DATA / 'eval-base.npz'),
                                         source=digest(Path(__file__))))
    opts = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    model, info = AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(info.values()), repr(info))
    model = model.to('cuda').eval()
    yes, no = [tokenizer.convert_tokens_to_ids(k) for k in ('yes', 'no')]
    check(yes != no and all(tokenizer.encode(k, add_special_tokens=False) == [v]
                             for k, v in [('yes', yes), ('no', no)]), 'Answer tokens')
    prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    start = time.monotonic()
    tokens = tokenizer(pairs, add_special_tokens=False, padding=False,
                       truncation=False, return_attention_mask=False).input_ids
    seq = [prefix + t + suffix for t in tokens]
    order = np.argsort([len(t) for t in seq], kind='stable')
    check(len(seq[order[-1]]) < 2048, 'Unexpected length')
    scores = np.zeros(len(pairs), 'f')
    with torch.inference_mode():
        for i in range(0, len(seq), 64):
            group = order[i:i + 64]
            batch = tokenizer.pad({'input_ids': [seq[k] for k in group]},
                                  return_tensors='pt', padding=True).to('cuda')
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            scores[group] = (logits[:, yes] - logits[:, no]).cpu().numpy()
            if i % 4096 == 0:
                print(i, len(pairs), time.monotonic() - start)
    check(np.isfinite(scores).all() and scores.std() > 0, 'Teacher collapse')
    result = np.zeros(ids.shape, dtype='f')
    result[ids >= 0] = scores
    path = DATA / 'qwen.npy'
    np.save(path, result)
    stats = dict(n=len(pairs), sha=digest(path), seconds=time.monotonic() - start,
                 peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                 tokens=sum(map(len, seq)), max_tokens=len(seq[order[-1]]))
    write_json(OUT / 'teacher.json', stats)
    print(stats)


if __name__ == '__main__':
    run()
