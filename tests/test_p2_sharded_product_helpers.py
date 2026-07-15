import json
from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_p2_sharded_product_pg import overlap_at  # noqa: E402
from publish_p2_b1125_sharded_pg import (  # noqa: E402
    generation_metadata_matches,
    generation_metadata_upgradeable,
    load_source_manifest,
)
from prepare_p2_b1125_streaming_pg import database_id  # noqa: E402
from summarize_p2_beir15_native_matrix import (  # noqa: E402
    load_baseline,
    query_digest,
)
from summarize_p2_mteb10_native_matrix import (  # noqa: E402
    safe_name as mteb_safe_name,
)


def write_artifact(path: Path, value: str = 'fixture\n') -> str:
    path.write_text(value, encoding='utf-8')
    return str(path)


def test_database_id_policy_preserves_namespaced_mteb_ids() -> None:
    mteb_id = 'mteb-eng-v2:FiQA2018:default:test:d:3'

    assert database_id(
        mteb_id,
        'FiQA2018',
        'd',
        policy='exact',
    ) == mteb_id
    assert database_id(
        '3',
        'fiqa',
        'd',
        policy='beir15',
    ) == 'beir15:fiqa:d:3'


def test_mteb_safe_name_matches_native_index_naming() -> None:
    assert mteb_safe_name(
        'Touche2020Retrieval.v3',
    ) == 'touche2020retrieval_v3'
    assert database_id(
        'beir15:fiqa:d:3',
        'fiqa',
        'd',
        policy='beir15',
    ) == 'beir15:fiqa:d:3'


def test_load_source_manifest_requires_complete_identity(
    tmp_path: Path,
) -> None:
    outputs = {
        'lexical_vocabulary': write_artifact(tmp_path / 'tokens.json', '[]\n'),
        'query_atoms': write_artifact(tmp_path / 'queries.jsonl'),
        'query_calibration_stats': write_artifact(tmp_path / 'stats.npz'),
    }
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps({
        'contract': {
            'budget_ratio': 1.125,
            'dataset': 'smoke',
        },
        'outputs': outputs,
        'partitions': [
            {
                'document_count': 2,
                'partition_id': 0,
                'postings': 4,
                'relation': 'public.smoke_p0000',
            },
            {
                'document_count': 1,
                'partition_id': 1,
                'postings': 2,
                'relation': 'public.smoke_p0001',
            },
        ],
        'schema': 'p2_b1125_streaming_pg_v1',
    }) + '\n', encoding='utf-8')

    payload = load_source_manifest(manifest_path, dataset='smoke')

    assert len(payload['partitions']) == 2
    assert payload['partitions'][1]['partition_id'] == 1


def test_generation_metadata_allows_only_engine_size() -> None:
    expected = {'dataset': 'smoke', 'partition_id': 0}

    assert generation_metadata_matches(expected, expected)
    assert generation_metadata_matches(
        {**expected, 'generation_bytes': 4096},
        expected,
    )
    assert not generation_metadata_matches(
        {**expected, 'generation_bytes': 4096, 'unexpected': True},
        expected,
    )
    assert not generation_metadata_matches(
        {**expected, 'partition_id': 1},
        expected,
    )


def test_generation_metadata_upgrade_is_limited_to_compatibility() -> None:
    expected = {
        'dataset': 'smoke',
        'model_id': 'p2-smoke',
        'partition_id': 0,
        'scoring_profile': 'p2_unified_sparse_dot_v1',
    }
    legacy = {
        'dataset': 'smoke',
        'generation_bytes': 4096,
        'partition_id': 0,
    }

    assert generation_metadata_upgradeable(legacy, expected)
    assert not generation_metadata_upgradeable(expected, expected)
    assert not generation_metadata_upgradeable(
        {**legacy, 'partition_id': 1},
        expected,
    )
    assert not generation_metadata_upgradeable(
        {**legacy, 'unexpected': True},
        expected,
    )


def test_overlap_and_digest_are_order_sensitive_where_required() -> None:
    assert overlap_at(['a', 'b'], ['b', 'a'], 2) == 1.0
    assert overlap_at(['a'], ['a', 'b'], 2) == 0.5
    assert query_digest(['a', 'b']) != query_digest(['b', 'a'])


def test_legacy_baseline_requires_explicit_contract_relaxation(
    tmp_path: Path,
) -> None:
    path = tmp_path / 'baseline.json'
    summary = {
        'candidate_upper_bound': 1.0,
        'map_at_100': 1.0,
        'mrr_at_20': 1.0,
        'ndcg_at_10': 1.0,
        'recall_at_100': 1.0,
    }
    path.write_text(json.dumps({
        'dataset': 'smoke',
        'k': 1000,
        'rows': [{
            'query_rows': [{
                'metrics': summary,
                'query_id': 'q1',
            }],
            'source': 'dense',
            'summary': {**summary, 'query_count': 1},
        }],
    }) + '\n', encoding='utf-8')

    metrics, query_ids, _payload = load_baseline(
        path,
        dataset='smoke',
        require_current_contract=False,
        source='dense',
    )
    assert query_ids == ['q1']
    assert metrics['recall_at_100'] == 1.0
