"""One-shot L4.19 TRAIN evaluation. All index decisions already pinned."""

import json
from pathlib import Path
import sys

import torch

from l4_axis import calibration, trusted
from l4_decide import ROUTE
from l4_ladder import load
from l4_prior_bank import compile_queries, groups, judgments
from l4_prior_labels import read_rows
from l4_ps_encode import SUPPLY, questions
from l4_repair import verified
from l4_response_fit import enable
from l4_run import BASE, ROOT, check, save, verify
from l4_switch_fresh import documents, select
from l4_views import rephrase
from l4_wikiqa import digest, stable


def unseen(docs, bank, prior):
    sys.path.insert(0, str(BASE / 'L1/cache/exposure-deps'))
    import pyarrow.parquet as pq

    src = verify(ROOT / 'runs/j07', SUPPLY)
    used = json.loads((src / 'claims.json').read_text())
    records = pq.read_table(src / 'train.parquet', use_threads=False).to_pylist()
    batch = select(records, docs, used, trusted(), n=96)
    check(len(used) == 80 and prior == [digest(stable(batch[i:i + 32]))
                                        for i in (0, 32)], 'Exposure drift')
    held = batch[64:]
    roots = {c['group'] for c in held}
    old = {c['group'] for c in used}
    for s in 'fab':
        old.update(groups(read_rows(bank, s)))
    check(len(old) == 144 and len(roots) == 32 and not roots & old, 'Group leak')
    check(not any(d['fit'] for d in docs if d['group'] in roots), 'Fit leak')
    a = questions(held)
    return [a, rephrase(a, 'B')], digest(stable(held))


@torch.inference_mode()
def main(out, name, pin):
    enable()
    _, audit = verified(name, pin)
    fit, info = verified(*audit['source'])
    check(audit['ready'] and info['ready'], 'No fresh authorization')
    _, label = verified(*info['source'])
    bank, meta = verified(*label['source'])
    table = load(bank, 'docs')
    docs, d, _ = documents()
    idf, unit = calibration('j18', ROUTE)
    check(unit == meta['unit'] and fit.is_dir(), 'Frozen replay')
    rows, fingerprint = unseen(docs, bank, meta['prior'])
    check(judgments(rows[0]) == judgments(rows[1]), 'Frame drift')
    compile_queries(out, 'next', docs, d, rows, idf, table)
    save(out / 'next.json', judgments(rows[0]))
    save(out / 'summary.json', dict(source=[name, pin], groups=fingerprint))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
