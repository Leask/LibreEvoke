"""Bengali lexical channel and the frozen article-conditioned learner."""

from collections import Counter

import numpy as np
import regex
from scipy import sparse

from l1_encode import check
import l2_bn_encode as encoder
from l2_evidence_supply import norm
from l2_fiqa_run import run
from l2_sw_fit import PassageSource, experiment as learn

SOURCE = PassageSource('j6611', 'j6612', 'L2.66b-bengali-encoding', encoder)
STAGE = 'L2.66c-siblings'
WORD = regex.compile(r'[\p{L}\p{N}_][\p{L}\p{N}\p{M}_\u200c\u200d]*')


def terms(text):
    return Counter(WORD.findall(norm(text)))


def bm25(questions, documents):
    """Use document-local counts, not a Python object per posting."""
    vocab, lengths = {}, []
    cols, counts, ptr = [], [], [0]
    for text in documents:
        row = terms(text)
        lengths.append(row.total())
        for key, freq in row.items():
            cols.append(vocab.setdefault(key, len(vocab)))
            counts.append(freq)
        ptr.append(len(cols))
    avg = np.mean(lengths)
    check(avg > 0., 'Empty vocabulary')
    shape = len(documents), len(vocab)
    d = sparse.csr_matrix((np.asarray(counts, dtype='f8'), cols, ptr), shape=shape)
    del cols, counts
    d.sort_indices()
    check(d.has_canonical_format, 'Document keys')
    df = np.bincount(d.indices, minlength=len(vocab))
    norm_d = 1.2 * (.25 + .75 * np.array(lengths) / avg)
    d.data = (2.2 * d.data / (np.repeat(norm_d, np.diff(d.indptr)) + d.data)).astype('f2').astype('f4')
    check((d.data > 0.).all() and np.isfinite(d.data).all(), 'Document rounding')
    qcols, qptr = [], [0]
    for text in questions:
        qcols.extend(sorted(vocab[key] for key in terms(text) if key in vocab))
        qptr.append(len(qcols))
    values = np.log((1 + len(documents)) / (.5 + df[np.asarray(qcols, dtype='i4')]))
    q = sparse.csr_matrix((values.astype('f4'), qcols, qptr), shape=(len(questions), len(vocab)))
    check(q.has_canonical_format and (q.data > 0.).all(), 'Question keys')
    return q, d


def experiment(out):
    result = learn(out, source=SOURCE, lexical=bm25)
    check(result['summary']['training_questions'] == 979, 'Question alignment')
    check(all(h['pairs'] == 5113 for h in result['fits'].values()), 'Pair alignment')
    return dict(**result, regex_version=regex.__version__)


if __name__ == '__main__':
    run(STAGE, experiment)
