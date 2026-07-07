from scripts.audit_m649_counterfactual_displacement import extract_run_audit
from scripts.audit_m649_counterfactual_displacement import oriented_auc
from scripts.audit_m649_counterfactual_displacement import summarize_separability


def row(doc_id, rank, label=0, score=0.0):
    return {
        'atom_signed_dot': score,
        'bm25_score': score,
        'dataset': 'toy',
        'doc_id': doc_id,
        'fused_rank': rank,
        'fused_score': score,
        'label': label,
        'lexical_idf_overlap': score,
        'p1_score': score,
        'query_id': 'q1',
        'rel_score': float(label),
        'split': 'eval',
        'term_coverage': score,
        '_m641_model_score': score,
    }


def ranked_with_changes():
    baseline = [row(f'd{i}', i, 0, 0.0) for i in range(1, 101)]
    baseline[95] = row('slot_safe', 96, 0, 0.0)
    baseline[96] = row('slot_danger', 97, 1, 0.1)
    good = row('good_under', 120, 1, 5.0)
    bad = row('bad_under', 130, 0, -5.0)
    baseline.extend([good, bad])
    candidate = list(baseline)
    slot_safe_index = next(
        index for index, item in enumerate(candidate)
        if item['doc_id'] == 'slot_safe'
    )
    slot_danger_index = next(
        index for index, item in enumerate(candidate)
        if item['doc_id'] == 'slot_danger'
    )
    good_index = next(
        index for index, item in enumerate(candidate)
        if item['doc_id'] == 'good_under'
    )
    bad_index = next(
        index for index, item in enumerate(candidate)
        if item['doc_id'] == 'bad_under'
    )
    candidate[slot_safe_index], candidate[good_index] = (
        candidate[good_index],
        candidate[slot_safe_index],
    )
    candidate[slot_danger_index], candidate[bad_index] = (
        candidate[bad_index],
        candidate[slot_danger_index],
    )
    return baseline, candidate


def test_extract_run_audit_counts_safe_and_destructive_pairs() -> None:
    baseline, candidate = ranked_with_changes()
    audit = extract_run_audit(
        baseline={'toy\0q1': baseline},
        features=('p1_score', 'bm25_score', 'atom_signed_dot'),
        run_name='toy_run',
        run_rankings={'toy\0q1': candidate},
    )

    assert audit['event_counts']['promoted_positive'] == 1
    assert audit['event_counts']['promoted_nonpositive'] == 1
    assert audit['event_counts']['displaced_positive'] == 1
    assert audit['event_counts']['displaced_nonpositive'] == 1
    assert audit['pair_counts']['safe_positive_replacement'] == 1
    assert audit['pair_counts']['destructive_positive_displacement'] == 1


def test_summarize_separability_reports_oriented_auc() -> None:
    baseline, candidate = ranked_with_changes()
    audit = extract_run_audit(
        baseline={'toy\0q1': baseline},
        features=('p1_score', 'bm25_score', 'atom_signed_dot'),
        run_name='toy_run',
        run_rankings={'toy\0q1': candidate},
    )
    summary = summarize_separability(audit, seed=6491)

    assert summary['pair_count'] == 2
    assert summary['univariate']['m646_score_delta']['oriented_auc'] == 1.0


def test_oriented_auc_returns_none_for_single_class() -> None:
    assert oriented_auc([1, 1], [0.1, 0.2]) is None
