from scripts.evaluate_p1_native_atoms_pg import QueryAtoms
from scripts.train_m677_bounded_atom_boost_compiler import AtomBoostModel
from scripts.train_m677_bounded_atom_boost_compiler import apply_model
from scripts.train_m677_bounded_atom_boost_compiler import best_result
from scripts.train_m677_bounded_atom_boost_compiler import split_teacher_events
from scripts.train_m677_bounded_atom_boost_compiler import stable_bucket


def test_stable_bucket_is_deterministic_and_bounded() -> None:
    left = stable_bucket('dataset:q1', 5)
    right = stable_bucket('dataset:q1', 5)

    assert left == right
    assert 0 <= left < 5


def test_split_teacher_events_uses_query_level_holdout() -> None:
    teacher = {
        'demo': {
            'q1': [{'positive_doc_id': 'd1'}],
            'q2': [{'positive_doc_id': 'd2'}],
        },
    }
    holdout = stable_bucket('demo:q1', 5)

    train, test = split_teacher_events(
        teacher,
        holdout_bucket=holdout,
        split_buckets=5,
    )

    assert 'q1' in test['demo']
    assert 'q1' not in train.get('demo', {})


def test_apply_model_uses_boosts_and_query_conditioned_expansion() -> None:
    query = QueryAtoms(
        atom_ids=[1, 2],
        atom_impacts=[1.0, -2.0],
        query_id='q1',
        text='demo',
    )
    model = AtomBoostModel(
        boosts={1: 1.2, 2: 0.5},
        expansion_rules={1: [(3, -0.75)], 9: [(4, 1.0)]},
        norm=1.0,
    )

    generated = apply_model(
        args=type('Args', (), {
            'append_count': 2,
            'expansion_scale': 0.1,
            'max_query_atoms': 10,
            'source_query_head': 4,
        })(),
        model=model,
        query=query,
    )

    weights = dict(zip(
        generated.atom_ids,
        generated.atom_impacts,
        strict=False,
    ))
    assert weights[1] == 1.2
    assert weights[2] == -1.0
    assert weights[3] == -0.07500000000000001
    assert 4 not in weights


def test_best_result_prefers_target_then_recall() -> None:
    def result(target: float, recall: float) -> dict[str, object]:
        return {
            'surface': {
                'variants': [{
                    'delta_vs_baseline': {
                        'map_at_100': 0.0,
                        'recall_at_100': recall,
                    },
                    'summary': {
                        'mean_top95_overlap': 1.0,
                        'target_hit_at_100': target,
                    },
                }],
            },
        }

    assert best_result([result(0.1, 1.0), result(0.2, 0.0)]) == result(0.2, 0.0)
