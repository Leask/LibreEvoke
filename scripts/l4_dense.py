"""Development reference only. No student or supervision outputs."""

import json
from pathlib import Path
import sys
import time

import numpy as np

from l4_encode import supply
from l4_judge import validate
from l4_run import BASE, check, save, sha
from l4_score import LEX, lexical, ranks, traverse
from l4_wikiqa import stable


PIN = 'ee36e27f5fca0f9601494109d606bd1f3a545961a9b398e235cc9e306bab60fb'


def load():
    # Same audited, pinned local implementation as L1.1. No Hub code fetch.
    pins = Path(__file__).with_name('l11_pins.json')
    check(sha(pins) == PIN, 'Dense manifest')
    spec = json.loads(pins.read_text())['9B']
    folder = BASE / 'L1/text-v1/models/9B'
    validate(folder, spec['files'], spec['sha'])
    sys.path.insert(0, str(BASE / 'L1/text-v1/pkg'))
    import torch
    import transformers as hf

    check(hf.__version__ == '5.11.0', 'Dense dependencies')
    opts = dict(local_files_only=True, trust_remote_code=True)
    processor = hf.AutoProcessor.from_pretrained(str(folder), **opts)
    model, info = hf.AutoModel.from_pretrained(
        str(folder), **opts, dtype=torch.bfloat16, use_safetensors=True,
        attn_implementation='sdpa', output_loading_info=True)
    check(not any(info.get(k) for k in ('missing_keys', 'unexpected_keys',
                                        'mismatched_keys', 'error_msgs')), 'Weights')
    model.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def encode(texts):
        batch = [processor(text=t) for t in texts]
        length = max(x['input_ids'].size(-1) for x in batch)
        check(length <= 2048, 'Dense context')
        inputs = {}
        for key in ('input_ids', 'attention_mask', 'position_ids'):
            if key in batch[0]:
                data = [torch.nn.functional.pad(x[key], (0, length - x[key].size(-1)))
                        for x in batch]
                inputs[key] = torch.cat(data, dim=-2).cuda()
        z = model(**inputs).embeddings.float()
        check(z.shape == (len(texts), 4096) and torch.isfinite(z).all()
              and z.norm(dim=1).min() > 0, 'Dense output')
        return torch.nn.functional.normalize(z, dim=1).cpu().numpy()

    return encode, spec['sha']


def embed(encode, rows):
    order = np.argsort([len(t) for t in rows], kind='stable')
    values = np.empty((len(rows), 4096), np.float32)
    start = time.monotonic()
    for i in range(0, len(rows), 8):
        idx = order[i:i + 8]
        values[idx] = encode([rows[j] for j in idx])
        if i % 512 == 0:
            print(i, len(rows), round(time.monotonic() - start, 2))
    return values


def main(out):
    source = supply()
    docs = json.loads((source / 'docs.json').read_text())
    items = json.loads((source / 'dev.json').read_text())
    queries = [row['query'] for row in items]
    encode, model = load()
    cosines = []
    for texts in (queries[:8], docs[:8]):
        single = np.vstack([encode([text]) for text in texts])
        cosines.extend((single * encode(texts)).sum(1).tolist())
    check(min(cosines) >= .998, 'Batch probe')
    query = embed(encode, queries)
    documents = embed(encode, docs)
    dense = query @ documents.T
    bm, _ = traverse(*lexical(queries, docs))
    baselines = dict(dense=dense, dense_bm25=dense + LEX * bm)
    metrics = {}
    for name, scores in baselines.items():
        values = ranks(scores, items)
        metrics[name] = values.mean(0).tolist()
        np.save(out / (name + '.npy'), values, allow_pickle=False)
    import torch

    summary = dict(model=model, documents=len(docs), queries=len(queries), metrics=metrics,
                   min_cosine=min(cosines), peak=torch.cuda.max_memory_allocated())
    save(out / 'summary.json', summary)
    print(stable(summary))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
