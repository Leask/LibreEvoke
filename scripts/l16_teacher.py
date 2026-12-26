"""Post-lock transfer diagnostic. No teacher features or label changes."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle, source
from l14_teacher import PREFIX, REV, SUFFIX, prompt, verify
from l15_slates import DATA, LEGACY, OUT, receipt
from l16_pool import sources


def prompts(name, ids):
    if name == 'trec':
        rows, docs, _ = sources()
        instr = 'Given a web search query, retrieve relevant passages that answer the query'
        return [f'<Instruct>: {instr}\n<Query>: {q["query"]}\n<Document>: {docs[j]}'
                for q, row in zip(rows, ids, strict=True) for j in row]
    with chdir(LEGACY):
        db = source('wands')
    return [prompt(q['text'], db['document'][j]['text'])
            for q, row in zip(db['query'], ids, strict=True) for j in row]


@torch.inference_mode()
def assess(pairs, model, tokenizer):
    prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    yes, no = [tokenizer.convert_tokens_to_ids(k) for k in ('yes', 'no')]
    check(yes != no and all(tokenizer.encode(k, add_special_tokens=False) == [v]
                             for k, v in [('yes', yes), ('no', no)]), 'Answer tokens')
    seq = [prefix + t + suffix for t in
           tokenizer(pairs, add_special_tokens=False, truncation=False).input_ids]
    check(max(map(len, seq)) <= 2048, 'Long sequence')
    order = np.argsort([len(s) for s in seq], kind='stable')
    scores = np.zeros(len(pairs), 'f')
    for i in range(0, len(seq), 64):
        group = order[i:i + 64]
        batch = tokenizer.pad({'input_ids': [seq[k] for k in group]},
                              return_tensors='pt', padding=True).to('cuda')
        out = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        scores[group] = (out[:, yes] - out[:, no]).cpu().numpy()
    check(np.isfinite(scores).all() and scores.std() > 0., 'Teacher failure')
    return scores


def run():
    idle()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    audit = receipt('audit')
    folder = (Path('../models/Qwen/Qwen3-Reranker-0.6B') / REV).resolve()
    verify(folder)
    opts = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, padding_side='left', **opts)
    model, info = AutoModelForCausalLM.from_pretrained(
        folder, use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
        output_loading_info=True, **opts)
    check(not any(info.values()), 'Weight mismatch')
    idle()
    model = model.to('cuda').eval()
    stats = {}
    for name in ('trec', 'wands'):
        src = DATA / (name + '-predictions.npz')
        check(digest(src) == audit['panels'][name]['sha'], 'Frozen candidates')
        with np.load(src) as z:
            ids = z['ids']
        check((ids >= 0).all(), 'Incomplete slate')
        start = time.monotonic()
        scores = assess(prompts(name, ids), model, tokenizer).reshape(ids.shape)
        dest = DATA / (name + '-teacher.npy')
        check(not dest.exists(), 'Existing predictions')
        np.save(dest, scores)
        stats[name] = dict(n=scores.size, seconds=time.monotonic() - start, sha=digest(dest))
        print(name, stats[name])
    bind(OUT / 'teacher.json', dict(files=stats, code=digest(Path(__file__)), revision=REV,
                                   audit=digest(OUT / 'audit.json')))


if __name__ == '__main__':
    run()
