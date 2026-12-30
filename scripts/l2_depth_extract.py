"""Use one instrumented mSlideOn query pass; retain features only."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_depth_kd import P, features
from l2_fiqa_run import CODE, OLD, PINS, cos, parent, run
from l2_sw_encode import marked, quantize
from l2_teacher_panel import SOURCE, chunk, offline, panel


BENGALI = 'b4650afa9ab7e570fe2a19a5f0f93916d21a049076111e5e1e5ca21f0cefa6d6'
PANEL = 'e8ae88c05f3ed301e0de7a218024b6ad739f00ee408190db3534d7ec56a48228'
WEMM = '2b3739f77ec75b3b910a891bc775e0d153ba23d5793207a705384415af8f97a4'
LEXICAL = 'bc84d0992b6e1ac41b165ddf4e0614ddb9d1b40a14be6097f3cc597e3407275b'
SEED = 27301
STAGE = 'L2.73a-depth'


def source():
    _, evidence = parent('t7013', PANEL)
    check(evidence['dense'] == WEMM and evidence['summary'] == dict(dense=True, cross=False),
          'Teacher decision')
    check(evidence['encoder'] == BENGALI and evidence['lexical'] == LEXICAL, 'Parents')
    folder, enc = parent('j6612', BENGALI)
    check(enc['parent'] == SOURCE and enc['model'] == 'ef8016025bfd0ea10e44ee27c4038a5852b1018a', 'Student')
    for path in CODE.glob('*.py'):
        for sig in (evidence, enc):
            if path.name in sig['code']:
                check(digest(path) == sig['code'][path.name], 'Drift: ' + path.name)
    questions, _, data, meta = panel()
    check(evidence['panel'] == meta, 'Panel')
    pieces = []
    for path in sorted(folder.glob('query-*.npz')):
        check(sum(x.shape[0] for x in pieces) == int(path.stem.split('-')[1]), 'Offset')
        pieces.append(sparse.load_npz(path))
    query = sparse.vstack(pieces, format='csr')[data['qid']]
    check(query.has_canonical_format and query.shape == (531, 32768), 'Query')
    return questions, query, data


def setup():
    import torch
    import l12_witness
    import l2_screen as original

    check(digest(Path(l12_witness.__file__)) == PINS['l12_witness'], 'Loader')
    l12_witness.idle()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    with chdir(OLD / 'code'):
        english, _ = l12_witness.load_model()
        del english
        torch.cuda.empty_cache()
    model, tok = original.multilingual()
    check(len(model.backbone.layers) == 22 and model.head.lift.bias is None, 'Architecture')
    check(tok.padding_side == 'right' and not model.settings['prompts']['query'], 'Prompt')
    return model, tok


def project(model, state, mask):
    import torch.nn.functional as f

    for layer in model.projections:
        state = layer(state)
    check(state.ndim == 3 and state.shape[:2] == mask.shape, 'Hidden shape')
    return f.normalize(state[mask].float(), dim=1)


def block(model, tok, questions, q, directions):
    import torch
    from torch.nn.functional import normalize

    marker = tok.convert_tokens_to_ids(model.config.tokenizer_settings['query_prefix'])
    check(marker is not None and marker != tok.unk_token_id, 'Marker')
    data = marked(tok, questions, marker)
    mask = data.attention_mask.bool()
    middle, final, lifted = [], [], []
    hooks = [
        model.backbone.layers[10].register_forward_hook(lambda _, args, z: middle.append(z.clone())),
        model.backbone.register_forward_hook(lambda _, args, z: final.append(z.last_hidden_state)),
        model.head.register_forward_pre_hook(lambda _, args: lifted.append(args[0])),
    ]
    try:
        code = model(**data, task='query')['sentence_embedding']
    finally:
        for handle in hooks:
            handle.remove()
    check(len(middle) == len(final) == 1, 'Missing tap')
    rebuilt = quantize(sparse.csr_matrix(code.float().cpu().numpy()), 64)
    agreement = cos(q, rebuilt)
    check(agreement >= .95, 'Query replay')
    torch.cuda.synchronize()
    start = time.monotonic()
    mid = project(model, model.backbone.final_norm(middle[0]), mask)
    last = normalize(torch.cat(lifted).float(), dim=1)
    ref = project(model, final[0], mask)
    check(last.shape == ref.shape == mid.shape and last.shape[1] == 128, 'Token count')
    floor = float((last * ref).sum(1).min())
    check(floor > .999, 'Projection witness')
    lengths = mask.sum(1).tolist()
    out = []
    for i, (h, v) in enumerate(zip(last.split(lengths), mid.split(lengths), strict=True)):
        a, b = q.indptr[i:i + 2]
        basis = directions[torch.as_tensor(q.indices[a:b], device='cuda', dtype=torch.long)]
        u1 = (basis @ h.T).double().cpu().numpy()
        v1 = (basis @ v.T).double().cpu().numpy()
        sim = (h * v).sum(1).double().cpu().numpy()
        out.append(features(q.data[a:b].astype(float), u1, v1, sim))
    return np.vstack(out), agreement, floor, time.monotonic() - start


def extract(model, tok, texts, q):
    import torch
    from torch.nn.functional import normalize

    check(len(texts) == q.shape[0] and len(texts) >= 256 and np.diff(q.indptr).min() > 0, 'Examples')
    with torch.no_grad():
        head = model.head
        directions = normalize(head.W_enc.T.float() @ head.lift.weight.float(), dim=1)
        check(directions.shape == (32768, 128), 'Atom directions')
        chunks = []
        anchor = projection = 1.
        extra = 0.
        torch.cuda.synchronize()
        start = time.monotonic()
        for i in range(0, len(texts), 16):
            s = slice(i, i + 16)
            x, replay, witness, elapsed = block(model, tok, texts[s], q[s], directions)
            anchor = min(anchor, replay)
            projection = min(projection, witness)
            extra += elapsed
            chunks.append(x)
            if i + 16 in (32, 256) or i + 16 >= len(texts):
                print('Captured', min(i + 16, len(texts)), anchor, projection, flush=True)
        total = time.monotonic() - start
    features_all = np.vstack(chunks)
    check(features_all.shape == (q.nnz, P), 'Coverage')
    return features_all, dict(query_min=anchor, projection_min=projection, postprocess=extra,
                               instrumented=total, rows=q.shape[0], atoms=q.nnz,
                               peak=torch.cuda.max_memory_allocated())


def experiment(out):
    texts, q, data = source()
    model, tok = setup()
    x, report = extract(model, tok, texts, q)
    files = {}
    chunk(out, files, 'depth.npz', features=x, weights=q.data, keys=q.indices, ptr=q.indptr, ids=data['qid'])
    return dict(parent=PANEL, encoder=BENGALI, model_seed=SEED, files=files, summary=report)


if __name__ == '__main__':
    offline()
    run(STAGE, experiment, gpu=True)
