#!/usr/bin/env python3

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any


RUNS_ROOT = Path('/home/huoju/leask/runs')
OUTPUT_ROOT = RUNS_ROOT / 'full-stagea-eval-v1'


CHECKPOINTS: list[dict[str, Any]] = [
    {
        'name': 'm160a_stagea_v1_best',
        'short': 'stagea_v1_best',
        'priority': 'P0',
        'stage': 'Stage-A',
        'lineage': 'M160A B2 ancestor',
        'role': 'analysis/mainline anchor',
        'checkpoint': RUNS_ROOT / 'bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_best.pt',
        'eval_dir': RUNS_ROOT / 'ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1/stagea_v1_best',
        'pae_path': RUNS_ROOT / 'ii42-m160a-pae-geometry-probes-v1/per_checkpoint/stagea_v1_best/pae_geometry_probe.json',
        'followup_path': RUNS_ROOT / 'ii42-m160a-followup-geometry-probes-v1/stagea_v1_best/m160_followup_geometry_probe.json',
    },
    {
        'name': 'm160a_stagea_v1_latest',
        'short': 'stagea_v1_latest',
        'priority': 'P0',
        'stage': 'Stage-A',
        'lineage': 'M160A B2 ancestor',
        'role': 'analysis/mainline anchor',
        'checkpoint': RUNS_ROOT / 'bm25sae-m160a-pplx16384k96-stagea-v1/bm25sae_stagea_latest.pt',
        'eval_dir': RUNS_ROOT / 'ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1/stagea_v1_latest',
        'pae_path': RUNS_ROOT / 'ii42-m160a-pae-geometry-probes-v1/per_checkpoint/stagea_v1_latest/pae_geometry_probe.json',
        'followup_path': RUNS_ROOT / 'ii42-m160a-followup-geometry-probes-v1/stagea_v1_latest/m160_followup_geometry_probe.json',
    },
    {
        'name': 'm160a_stagea_cont_e3_best',
        'short': 'stagea_cont_e3_best',
        'priority': 'P0',
        'stage': 'Stage-A',
        'lineage': 'M160A B2 ancestor',
        'role': 'analysis/mainline anchor',
        'checkpoint': RUNS_ROOT / 'bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_best.pt',
        'eval_dir': RUNS_ROOT / 'ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1/stagea_cont_e3_best',
        'pae_path': RUNS_ROOT / 'ii42-m160a-pae-geometry-probes-v1/per_checkpoint/stagea_cont_e3_best/pae_geometry_probe.json',
        'followup_path': RUNS_ROOT / 'ii42-m160a-followup-geometry-probes-v1/stagea_cont_e3_best/m160_followup_geometry_probe.json',
    },
    {
        'name': 'm160a_stagea_cont_e3_latest',
        'short': 'stagea_cont_e3_latest',
        'priority': 'P0',
        'stage': 'Stage-A',
        'lineage': 'M160A B2 ancestor',
        'role': 'analysis/mainline anchor',
        'checkpoint': RUNS_ROOT / 'bm25sae-m160a-pplx16384k96-stagea-cont-e3-v1/bm25sae_stagea_latest.pt',
        'eval_dir': RUNS_ROOT / 'ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1/stagea_cont_e3_latest',
        'pae_path': RUNS_ROOT / 'ii42-m160a-pae-geometry-probes-v1/per_checkpoint/stagea_cont_e3_latest/pae_geometry_probe.json',
        'followup_path': RUNS_ROOT / 'ii42-m160a-followup-geometry-probes-v1/stagea_cont_e3_latest/m160_followup_geometry_probe.json',
    },
    {
        'name': 'm160a_broad_stageb',
        'short': 'broad_stageb',
        'priority': 'P0',
        'stage': 'Stage-B',
        'lineage': 'M160A B2 descendant control',
        'role': 'analysis/control, not Stage-A candidate',
        'checkpoint': RUNS_ROOT / 'bm25sae-m160a-latest-stageb-direct-v1/bm25sae_stageb_best.pt',
        'eval_dir': RUNS_ROOT / 'ii42-m160a-fixed-profile-full-corpus-eval-matrix-v1/broad_stageb',
        'pae_path': RUNS_ROOT / 'ii42-m160a-pae-geometry-probes-v1/per_checkpoint/broad_stageb/pae_geometry_probe.json',
        'followup_path': RUNS_ROOT / 'ii42-m160a-followup-geometry-probes-v1/broad_stageb/m160_followup_geometry_probe.json',
    },
    {
        'name': 'b2_recall020_broad_step12000',
        'short': 'b2-recall020-broad-step12000',
        'priority': 'P0',
        'stage': 'Stage-B',
        'lineage': 'M160A B2 descendant',
        'role': 'analysis/control, not Stage-A candidate',
        'checkpoint': RUNS_ROOT / 'ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-broad-step12000-v1/bm25sae_stageb_best.pt',
        'eval_dir': RUNS_ROOT / 'ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall020-broad-step12000',
        'pae_path': RUNS_ROOT / 'ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_broad_step12000/per_checkpoint/b2-recall020-broad-step12000/pae_geometry_probe.json',
        'followup_path': RUNS_ROOT / 'ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recall020-broad-step12000/m160_followup_geometry_probe.json',
    },
    {
        'name': 'b2_recall020_step12000',
        'short': 'b2-recall020-step12000',
        'priority': 'P1-control',
        'stage': 'Stage-B',
        'lineage': 'M160A B2 old-init descendant control',
        'role': 'analysis/control, provenance-tainted old-init comparator',
        'checkpoint': RUNS_ROOT / 'ii42-m160a-stageb-direct-c6-simple-ablate-b2-recall020-step12000-v1/bm25sae_stageb_best.pt',
        'eval_dir': RUNS_ROOT / 'ii42-m160a-simple-c6-ablation-fixed-eval-v1/b2-recall020-step12000',
        'pae_path': RUNS_ROOT / 'ii42-m160a-simple-c6-ablation-geometry-v1/pae_rankings_top100_step_sweep/per_checkpoint/b2-recall020-step12000/pae_geometry_probe.json',
        'followup_path': RUNS_ROOT / 'ii42-m160a-simple-c6-ablation-geometry-v1/followup/b2-recall020-step12000/m160_followup_geometry_probe.json',
    },
    {
        'name': 'm180a_stagea_best',
        'priority': 'P1',
        'stage': 'Stage-A',
        'lineage': 'M180 clean branch',
        'role': 'optional P1, blocked exact-corpus eval',
        'checkpoint': RUNS_ROOT / 'ii42-m180a-clean-stagea-v1/bm25sae_stagea_best.pt',
    },
    {
        'name': 'm180a_stagea_latest',
        'priority': 'P1',
        'stage': 'Stage-A',
        'lineage': 'M180 clean branch',
        'role': 'optional P1, blocked exact-corpus eval',
        'checkpoint': RUNS_ROOT / 'ii42-m180a-clean-stagea-v1/bm25sae_stagea_latest.pt',
    },
    {
        'name': 'm180b_indexed_stageb',
        'priority': 'P1',
        'stage': 'Stage-B',
        'lineage': 'M180 clean branch descendant control',
        'role': 'optional P1, blocked exact-corpus eval',
        'checkpoint': RUNS_ROOT / 'ii42-m180b-indexed-stageb-v1/bm25sae_stageb_best.pt',
    },
    {
        'name': 'm170a_stagea_best',
        'priority': 'P1',
        'stage': 'Stage-A',
        'lineage': 'M170 cross-generation baseline',
        'role': 'optional P1, blocked exact-corpus eval',
        'checkpoint': RUNS_ROOT / 'ii42-m170a-broad-m150loss-v1/bm25sae_stagea_best.pt',
    },
    {
        'name': 'm170a_stagea_latest',
        'priority': 'P1',
        'stage': 'Stage-A',
        'lineage': 'M170 cross-generation baseline',
        'role': 'optional P1, blocked exact-corpus eval',
        'checkpoint': RUNS_ROOT / 'ii42-m170a-broad-m150loss-v1/bm25sae_stagea_latest.pt',
    },
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def safe_get(payload: dict[str, Any], path: str, default: Any = None) -> Any:
    value: Any = payload
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def fmt(value: Any, *, digits: int = 4) -> str:
    number = safe_float(value)
    if number is None:
        return 'NA'
    return f'{number:.{digits}f}'


def fmt_int(value: Any) -> str:
    number = safe_float(value)
    if number is None:
        return 'NA'
    return f'{number:.0f}'


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def dense_sae_overlap_from_rankings(path: Path) -> dict[str, float | None]:
    overlaps: list[float] = []
    recalls: list[float] = []
    first_positive_ranks: list[float] = []
    for row in read_jsonl(path):
        dense = [str(item[0]) for item in row.get('dense') or []]
        sae = [str(item[0]) for item in row.get('sae') or []]
        relevant = {str(item) for item in row.get('relevant') or []}
        if not dense or not sae:
            continue
        dense_set = set(dense[:100])
        sae_set = set(sae[:100])
        if not dense_set:
            continue
        overlaps.append(len(dense_set & sae_set) / len(dense_set | sae_set))
        recalls.append(len(dense_set & sae_set) / len(dense_set))
        for rank, doc_id in enumerate(sae[:100], start=1):
            if doc_id in relevant:
                first_positive_ranks.append(float(rank))
                break
    return {
        'dense_top100_to_sae_top100_jaccard_recomputed': mean(overlaps),
        'dense_top100_to_sae_top100_recall': mean(recalls),
        'sae_first_positive_rank_top100_hit_mean': mean(first_positive_ranks),
        'queries_counted': float(len(recalls)),
    }


def copy_if_exists(source: Path, target: Path) -> str | None:
    if not source.exists():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return str(target)


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join('---' if index == 0 else '---:' for index, _ in enumerate(headers)) + ' |',
    ]
    lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    return lines


def compact_eval_metrics(eval_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        'sae_recall100': safe_get(eval_payload, 'metrics.sae.recall@100'),
        'sae_mrr20': safe_get(eval_payload, 'metrics.sae.mrr@20'),
        'sae_ndcg10': safe_get(eval_payload, 'metrics.sae.ndcg@10'),
        'bm25_sae_recall100': safe_get(eval_payload, 'metrics.bm25_sae_score_fusion.recall@100'),
        'bm25_sae_mrr20': safe_get(eval_payload, 'metrics.bm25_sae_score_fusion.mrr@20'),
        'bm25_sae_ndcg10': safe_get(eval_payload, 'metrics.bm25_sae_score_fusion.ndcg@10'),
        'dense_recall100': safe_get(eval_payload, 'metrics.dense.recall@100'),
        'dense_mrr20': safe_get(eval_payload, 'metrics.dense.mrr@20'),
        'dense_ndcg10': safe_get(eval_payload, 'metrics.dense.ndcg@10'),
    }


def build_checkpoint_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_rows: list[dict[str, Any]] = []
    matrix_rows: list[dict[str, Any]] = []

    for spec in CHECKPOINTS:
        name = spec['name']
        checkpoint = Path(spec['checkpoint'])
        eval_dir = spec.get('eval_dir')
        eval_path = Path(eval_dir) / 'm110_full_corpus_index_eval.json' if eval_dir else None
        rankings_path = Path(eval_dir) / 'm110_full_corpus_rankings.jsonl' if eval_dir else None
        pae_path = Path(spec['pae_path']) if spec.get('pae_path') else None
        followup_path = Path(spec['followup_path']) if spec.get('followup_path') else None
        evaluated = all(
            path is not None and path.exists()
            for path in (eval_path, rankings_path, pae_path, followup_path)
        )

        stat = checkpoint.stat() if checkpoint.exists() else None
        manifest_row = {
            'name': name,
            'checkpoint_path': str(checkpoint),
            'checkpoint_size_bytes': stat.st_size if stat else None,
            'checkpoint_mtime': stat.st_mtime if stat else None,
            'checkpoint_sha256': sha256_file(checkpoint),
            'eval_status': 'evaluated_from_existing_exact_m130_artifacts' if evaluated else 'blocked_missing_exact_m130_eval_corpus',
            'priority': spec['priority'],
            'stage': spec['stage'],
            'lineage': spec['lineage'],
            'role': spec['role'],
            'source_eval_dir': str(eval_dir) if eval_dir else None,
            'source_followup_path': str(followup_path) if followup_path else None,
            'source_pae_path': str(pae_path) if pae_path else None,
        }
        manifest_rows.append(manifest_row)

        if not evaluated:
            continue

        assert eval_path is not None
        assert rankings_path is not None
        assert pae_path is not None
        assert followup_path is not None

        eval_payload = read_json(eval_path)
        pae_payload = read_json(pae_path)
        followup_payload = read_json(followup_path)
        overlap = dense_sae_overlap_from_rankings(rankings_path)

        dense = safe_get(pae_payload, 'probe.dense_geometry_preservation', {})
        deep = safe_get(followup_payload, 'deep_coverage.sae_summary', {})
        continuity = safe_get(followup_payload, 'local_continuity', {})
        utilization = safe_get(followup_payload, 'utilization', {})
        search_diag = safe_get(followup_payload, 'sae_search_diagnostics', {})
        atom_utility = safe_get(
            followup_payload,
            'atom_utility.bm25_sae_top100.summary',
            {},
        )
        dense_summary = {
            'checkpoint': name,
            'source_eval_rankings': str(rankings_path),
            'dense_top100_to_sae_top100_jaccard': safe_get(dense, 'dense_sae_jaccard'),
            'dense_top100_to_sae_top100_jaccard_recomputed': overlap['dense_top100_to_sae_top100_jaccard_recomputed'],
            'dense_top100_to_sae_top100_recall': overlap['dense_top100_to_sae_top100_recall'],
            'dense_top100_to_sae_top1000_recall': None,
            'dense_top100_to_sae_top1000_recall_note': 'not available because source rankings were persisted at top_k=100 and exact corpus is no longer present for a top1000 rerun',
            'dense_sae_spearman_union': safe_get(dense, 'dense_sae_spearman_union'),
            'pairwise_inversion_rate': safe_get(dense, 'dense_sae_pairwise_inversion'),
            'first_dense_positive_rank_drift': safe_get(dense, 'dense_vs_sae_first_positive_abs_rank_delta'),
            'query_neighbor_overlap': safe_get(continuity, 'query_active_atom_jaccard_mean'),
            'dense_positive_preservation_by_sae': safe_get(dense, 'dense_positive_preservation_by_sae'),
        }
        pae_summary = {
            'checkpoint': name,
            'active_atoms': safe_get(utilization, 'doc_live_atoms'),
            'dead_atom_ratio': safe_get(utilization, 'dead_doc_atom_ratio'),
            'query_live_atoms': safe_get(utilization, 'query_live_atoms'),
            'dead_query_ratio': safe_get(utilization, 'dead_query_atom_ratio'),
            'atom_df_entropy': safe_get(utilization, 'doc_atom_df_entropy'),
            'atom_df_gini': safe_get(utilization, 'doc_atom_df_gini'),
            'top1_percent_postings_share': safe_get(utilization, 'top_1pct_doc_atoms_postings_share'),
            'max_atom_df_ratio': None,
            'mean_postings_touched': safe_get(search_diag, 'postings_touched'),
            'mean_accumulator_entries': safe_get(search_diag, 'accumulator_entries'),
            'query_atom_jaccard': safe_get(continuity, 'query_active_atom_jaccard_mean'),
            'positive_negative_atom_margin': safe_get(atom_utility, 'positive_vs_negative_contribution_margin'),
        }
        recall_summary = {
            'checkpoint': name,
            'sae_recall100': safe_get(deep, 'recall@100'),
            'sae_recall1000': safe_get(deep, 'recall@1000'),
            'query_hit100': safe_get(deep, 'query_hit@100'),
            'query_hit1000': safe_get(deep, 'query_hit@1000'),
            'first_positive_rank_mean': overlap['sae_first_positive_rank_top100_hit_mean'],
            'first_positive_rank_mean_note': 'mean first positive rank among queries with a positive in persisted SAE top100 rankings; exact top1000 first-rank mean is not available in existing artifacts',
            'absent_positive_rate': 1.0 - float(safe_get(deep, 'query_hit@1000', 0.0)),
            'compressible_1000_to_100_rate': (
                float(safe_get(deep, 'query_hit@100', 0.0))
                / float(safe_get(deep, 'query_hit@1000', 1.0))
                if float(safe_get(deep, 'query_hit@1000', 0.0)) > 0.0
                else None
            ),
        }

        raw_target = OUTPUT_ROOT / 'raw_eval' / name
        copy_if_exists(eval_path, raw_target / 'm110_full_corpus_index_eval.json')
        copy_if_exists(rankings_path, raw_target / 'm110_full_corpus_rankings.jsonl')
        copy_if_exists(followup_path, raw_target / 'm160_followup_geometry_probe.json')
        copy_if_exists(pae_path, raw_target / 'pae_geometry_probe.json')

        write_json(
            OUTPUT_ROOT / 'dense_preservation' / name / 'dense_preservation.json',
            dense_summary,
        )
        write_json(
            OUTPUT_ROOT / 'pae_geometry' / name / 'pae_geometry.json',
            pae_summary,
        )
        write_json(
            OUTPUT_ROOT / 'sae_deep_recall' / name / 'sae_deep_recall.json',
            recall_summary,
        )

        (OUTPUT_ROOT / 'dense_preservation' / name / 'dense_preservation.md').write_text(
            '\n'.join([
                f'# Dense Preservation: {name}',
                '',
                f"- dense top100 / SAE top100 Jaccard: {fmt(dense_summary['dense_top100_to_sae_top100_jaccard'])}",
                f"- dense top100 in SAE top100 recall: {fmt(dense_summary['dense_top100_to_sae_top100_recall'])}",
                f"- dense/SAE Spearman union: {fmt(dense_summary['dense_sae_spearman_union'])}",
                f"- pairwise inversion: {fmt(dense_summary['pairwise_inversion_rate'])}",
                f"- query active atom Jaccard: {fmt(dense_summary['query_neighbor_overlap'])}",
                '',
            ]),
            encoding='utf-8',
        )
        (OUTPUT_ROOT / 'pae_geometry' / name / 'pae_geometry.md').write_text(
            '\n'.join([
                f'# PAE Geometry: {name}',
                '',
                f"- active doc atoms: {fmt_int(pae_summary['active_atoms'])}",
                f"- query live atoms: {fmt_int(pae_summary['query_live_atoms'])}",
                f"- top1% postings share: {fmt(pae_summary['top1_percent_postings_share'])}",
                f"- doc DF Gini: {fmt(pae_summary['atom_df_gini'])}",
                f"- mean postings touched: {fmt_int(pae_summary['mean_postings_touched'])}",
                f"- positive/negative atom margin: {fmt(pae_summary['positive_negative_atom_margin'])}",
                '',
            ]),
            encoding='utf-8',
        )
        (OUTPUT_ROOT / 'sae_deep_recall' / name / 'sae_deep_recall.md').write_text(
            '\n'.join([
                f'# SAE Deep Recall: {name}',
                '',
                f"- SAE R@100: {fmt(recall_summary['sae_recall100'])}",
                f"- SAE R@1000: {fmt(recall_summary['sae_recall1000'])}",
                f"- query hit@100: {fmt(recall_summary['query_hit100'])}",
                f"- query hit@1000: {fmt(recall_summary['query_hit1000'])}",
                f"- absent positive rate: {fmt(recall_summary['absent_positive_rate'])}",
                f"- compressible 1000->100: {fmt(recall_summary['compressible_1000_to_100_rate'])}",
                '',
            ]),
            encoding='utf-8',
        )

        matrix_rows.append({
            **manifest_row,
            **compact_eval_metrics(eval_payload),
            **{f'dense.{key}': value for key, value in dense_summary.items() if key != 'checkpoint'},
            **{f'pae.{key}': value for key, value in pae_summary.items() if key != 'checkpoint'},
            **{f'recall.{key}': value for key, value in recall_summary.items() if key != 'checkpoint'},
            'data.documents': safe_get(eval_payload, 'data.documents_with_embeddings'),
            'data.queries': safe_get(eval_payload, 'data.queries_with_embedding_and_relevance'),
            'eval.elapsed_seconds': safe_get(eval_payload, 'elapsed_seconds'),
            'followup.elapsed_seconds': safe_get(followup_payload, 'elapsed_seconds'),
        })

    return manifest_rows, matrix_rows


def decision_notes(rows: list[dict[str, Any]]) -> list[str]:
    by_name = {row['name']: row for row in rows}

    def value(name: str, key: str) -> float | None:
        return safe_float(by_name.get(name, {}).get(key))

    notes: list[str] = []
    v1_best = 'm160a_stagea_v1_best'
    v1_latest = 'm160a_stagea_v1_latest'
    cont_latest = 'm160a_stagea_cont_e3_latest'
    broad = 'm160a_broad_stageb'
    b2 = 'b2_recall020_broad_step12000'

    if v1_best in by_name and v1_latest in by_name:
        notes.append(
            'Stage-A v1 latest trades more fanout for better coverage: '
            f"R@1000 {fmt(value(v1_best, 'recall.sae_recall1000'))} -> "
            f"{fmt(value(v1_latest, 'recall.sae_recall1000'))}, top1% postings "
            f"{fmt(value(v1_best, 'pae.top1_percent_postings_share'))} -> "
            f"{fmt(value(v1_latest, 'pae.top1_percent_postings_share'))}."
        )
    if v1_latest in by_name and cont_latest in by_name:
        notes.append(
            'Continuation improves deep coverage and query continuity with lower top1% concentration than v1 latest: '
            f"R@1000 {fmt(value(v1_latest, 'recall.sae_recall1000'))} -> "
            f"{fmt(value(cont_latest, 'recall.sae_recall1000'))}; query atom Jaccard "
            f"{fmt(value(v1_latest, 'pae.query_atom_jaccard'))} -> "
            f"{fmt(value(cont_latest, 'pae.query_atom_jaccard'))}."
        )
    if cont_latest in by_name and broad in by_name:
        notes.append(
            'Broad Stage-B is not a cleaner preservation point: it raises SAE top100 recall but increases cost and high-DF concentration versus its Stage-A init.'
        )
    if broad in by_name and b2 in by_name:
        notes.append(
            'B2 recall020 broad step12000 improves SAE-only coverage and lowers serving fanout versus broad Stage-B: '
            f"R@1000 {fmt(value(broad, 'recall.sae_recall1000'))} -> "
            f"{fmt(value(b2, 'recall.sae_recall1000'))}; postings touched "
            f"{fmt_int(value(broad, 'pae.mean_postings_touched'))} -> "
            f"{fmt_int(value(b2, 'pae.mean_postings_touched'))}."
        )
    notes.append(
        'M180/M170 P1 checkpoints were located, but exact M130 PPLX all-data eval corpus is absent locally and on 192.168.100.11, so they are not mixed into the exact P0 matrix.'
    )
    return notes


def build_report(manifest_rows: list[dict[str, Any]], matrix_rows: list[dict[str, Any]]) -> str:
    evaluated_rows = [row for row in matrix_rows if row['eval_status'].startswith('evaluated')]
    manifest_by_name = {row['name']: row for row in manifest_rows}
    blocked = [
        row for row in manifest_rows
        if row['eval_status'] == 'blocked_missing_exact_m130_eval_corpus'
    ]

    lines: list[str] = [
        '# Full Stage-A Evaluation Report',
        '',
        'Generated: 2026-06-12',
        '',
        '## Scope',
        '',
        'This report standardizes the first-round P0 Stage-A geometry evaluation from existing exact-M130 artifacts. The original eval artifacts point to `/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus` with 993,336 embedded documents and 886 relevant queries. That corpus path is no longer present locally or on `192.168.100.11`, so P1 checkpoints are inventoried but not evaluated in the exact matrix.',
        '',
        '## Checkpoint Provenance',
        '',
    ]
    lines.extend(markdown_table(
        ['checkpoint', 'priority', 'stage', 'status', 'role'],
        [
            [
                f"`{row['name']}`",
                row['priority'],
                row['stage'],
                row['eval_status'],
                row['role'],
            ]
            for row in manifest_rows
        ],
    ))

    lines.extend([
        '',
        '## Dense Preservation Matrix',
        '',
    ])
    lines.extend(markdown_table(
        [
            'checkpoint',
            'dense/SAE J@100',
            'dense@100 in SAE@100',
            'dense@100 in SAE@1000',
            'Spearman',
            'inversion',
            'query atom Jaccard',
        ],
        [
            [
                f"`{row['name']}`",
                fmt(row.get('dense.dense_top100_to_sae_top100_jaccard')),
                fmt(row.get('dense.dense_top100_to_sae_top100_recall')),
                fmt(row.get('dense.dense_top100_to_sae_top1000_recall')),
                fmt(row.get('dense.dense_sae_spearman_union')),
                fmt(row.get('dense.pairwise_inversion_rate')),
                fmt(row.get('dense.query_neighbor_overlap')),
            ]
            for row in evaluated_rows
        ],
    ))

    lines.extend([
        '',
        '## PAE / Utilization Matrix',
        '',
    ])
    lines.extend(markdown_table(
        [
            'checkpoint',
            'active atoms',
            'query live atoms',
            'dead query ratio',
            'top1% postings share',
            'doc DF Gini',
            'postings touched',
            'accumulator entries',
        ],
        [
            [
                f"`{row['name']}`",
                fmt_int(row.get('pae.active_atoms')),
                fmt_int(row.get('pae.query_live_atoms')),
                fmt(row.get('pae.dead_query_ratio')),
                fmt(row.get('pae.top1_percent_postings_share')),
                fmt(row.get('pae.atom_df_gini')),
                fmt_int(row.get('pae.mean_postings_touched')),
                fmt_int(row.get('pae.mean_accumulator_entries')),
            ]
            for row in evaluated_rows
        ],
    ))

    lines.extend([
        '',
        '## SAE-Only Deep Recall Matrix',
        '',
    ])
    lines.extend(markdown_table(
        [
            'checkpoint',
            'SAE R@100',
            'SAE R@1000',
            'query hit@100',
            'query hit@1000',
            'first positive rank@100-hit',
            'absent positive rate',
            'compressible 1000->100',
        ],
        [
            [
                f"`{row['name']}`",
                fmt(row.get('recall.sae_recall100')),
                fmt(row.get('recall.sae_recall1000')),
                fmt(row.get('recall.query_hit100')),
                fmt(row.get('recall.query_hit1000')),
                fmt(row.get('recall.first_positive_rank_mean')),
                fmt(row.get('recall.absent_positive_rate')),
                fmt(row.get('recall.compressible_1000_to_100_rate')),
            ]
            for row in evaluated_rows
        ],
    ))

    lines.extend([
        '',
        '## Decision Notes',
        '',
    ])
    lines.extend(f'- {item}' for item in decision_notes(evaluated_rows))

    lines.extend([
        '',
        '## Controls And Non-Candidates',
        '',
        '- `m160a_broad_stageb` and `b2_recall020_broad_step12000` are Stage-B descendants and should be read as geometry controls, not Stage-A checkpoint candidates.',
        '- `m180b_indexed_stageb` is also a Stage-B descendant and remains optional P1 until exact-corpus geometry can be regenerated.',
        '- M170A checkpoints are cross-generation baselines only.',
        '',
        '## Blocked P1 Items',
        '',
    ])
    lines.extend(markdown_table(
        ['checkpoint', 'checkpoint file', 'reason'],
        [
            [
                f"`{row['name']}`",
                'found' if Path(row['checkpoint_path']).exists() else 'missing',
                'exact eval corpus `/home/huoju/leask/runs/m130-pplx-all-data-eval-corpus` is absent locally and on 192.168.100.11',
            ]
            for row in blocked
        ],
    ))

    lines.extend([
        '',
        '## Artifact Map',
        '',
        f"- Manifest: `{OUTPUT_ROOT / 'manifest/checkpoints.json'}`",
        f"- Matrix JSON: `{OUTPUT_ROOT / 'matrix/full_stagea_eval_matrix.json'}`",
        f"- Matrix Markdown: `{OUTPUT_ROOT / 'matrix/full_stagea_eval_matrix.md'}`",
        f"- Raw copied eval artifacts: `{OUTPUT_ROOT / 'raw_eval'}`",
        '',
    ])
    return '\n'.join(lines)


def main() -> int:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_rows, matrix_rows = build_checkpoint_rows()

    eval_config = {
        'requested_plan': str(Path.cwd() / 'full-stagea-eval-plan.md'),
        'output_root': str(OUTPUT_ROOT),
        'intended_eval_corpus': str(RUNS_ROOT / 'm130-pplx-all-data-eval-corpus'),
        'actual_data_status': 'source exact eval artifacts found for P0; exact corpus directory missing, so no new P1 rerun was performed',
        'doc_active_k': 96,
        'query_active_k': 96,
        'max_df_ratio': 0.12,
        'top_k': 100,
        'deep_top_k': 1000,
    }
    matrix_payload = {
        'config': eval_config,
        'manifest': manifest_rows,
        'matrix': matrix_rows,
        'decision_notes': decision_notes(matrix_rows),
    }

    write_json(OUTPUT_ROOT / 'manifest/checkpoints.json', manifest_rows)
    write_json(OUTPUT_ROOT / 'manifest/eval_config.json', eval_config)
    write_json(OUTPUT_ROOT / 'matrix/full_stagea_eval_matrix.json', matrix_payload)
    report = build_report(manifest_rows, matrix_rows)
    (OUTPUT_ROOT / 'matrix/full_stagea_eval_matrix.md').write_text(report, encoding='utf-8')
    (OUTPUT_ROOT / 'full_stagea_eval_report.md').write_text(report, encoding='utf-8')
    print(json.dumps({
        'output_root': str(OUTPUT_ROOT),
        'evaluated_checkpoints': [row['name'] for row in matrix_rows],
        'blocked_checkpoints': [
            row['name']
            for row in manifest_rows
            if row['eval_status'] == 'blocked_missing_exact_m130_eval_corpus'
        ],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
