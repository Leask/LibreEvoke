#!/usr/bin/env python3

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_OUTPUT_ROOT = Path('/home/huoju/leask/runs/ii42-qa-sparse-dot-first-v1')
DEFAULT_H160_ROOT = Path(
    '/home/huoju/leask/runs/ii42-rlt-sae-q1-data-mined-hard-v1/'
    'embedded_candidate_roots_h160_clean',
)
DEFAULT_M160A_ROOT = Path(
    '/home/huoju/leask/runs/'
    'ii42-m160a-stageb-direct-c6-official-dense-miss-v1',
)

DEFAULT_BASELINES = {
    'q2_stageb_current_b5_step1500': {
        'role': 'M311-main quality profile',
        'path': (
            '/home/huoju/leask/runs/'
            'ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/'
            'bm25sae_stageb_step1500.pt'
        ),
    },
    'q2_stageb_safe_b2_step6000': {
        'role': 'strict fallback / lower concentration / safe cost',
        'path': (
            '/home/huoju/leask/runs/'
            'ii42-q2-stageb-b2-main-a1-h160-clean-ce-q64d96-'
            'm310profile-b9000-v1/bm25sae_stageb_step6000.pt'
        ),
    },
    'q2_stageb_official_diag_b5_step2500': {
        'role': 'official / TREC / oldpos diagnostic',
        'path': (
            '/home/huoju/leask/runs/'
            'ii42-q2-stageb-b5-step8000-cont-lr1e6-b3000-v1/'
            'bm25sae_stageb_step2500.pt'
        ),
    },
}

DIAGNOSTIC_TOKENS = (
    'diagnostic',
    'oldpos',
    'old_only',
    'old-only',
    'pseudo',
    'unjudged',
    'blocker',
    'llm',
)

ROOT_FILES = (
    'candidate_rows.jsonl',
    'documents.jsonl',
    'queries.jsonl',
    'quality_qrels.json',
)


@dataclass(frozen=True)
class RootSpec:
    label: str
    path: Path


def parse_root_spec(value: str) -> RootSpec:
    if '=' in value:
        label, path = value.split('=', 1)
        label = label.strip()
        if not label:
            raise ValueError(f'invalid root spec label: {value}')
        return RootSpec(label=label, path=Path(path))
    path = Path(value)
    return RootSpec(label=path.name, path=path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )


def yaml_scalar(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if not text:
        return "''"
    if any(ch in text for ch in ':#{}[]&,*?|\n') or text.strip() != text:
        return json.dumps(text)
    return text


def yaml_lines(value: Any, *, indent: int = 0) -> list[str]:
    prefix = ' ' * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f'{prefix}{key}:')
                lines.extend(yaml_lines(item, indent=indent + 2))
            else:
                lines.append(f'{prefix}{key}: {yaml_scalar(item)}')
        return lines
    if isinstance(value, list):
        if not value:
            return [f'{prefix}[]']
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f'{prefix}-')
                lines.extend(yaml_lines(item, indent=indent + 2))
            else:
                lines.append(f'{prefix}- {yaml_scalar(item)}')
        return lines
    return [f'{prefix}{yaml_scalar(value)}']


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(yaml_lines(payload)) + '\n', encoding='utf-8')


def path_info(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        'exists': path.exists(),
        'path': str(path),
    }
    if path.exists():
        stat = path.stat()
        info.update(
            {
                'is_dir': path.is_dir(),
                'is_file': path.is_file(),
                'is_symlink': path.is_symlink(),
                'mtime': datetime.fromtimestamp(
                    stat.st_mtime,
                    tz=timezone.utc,
                ).isoformat(),
                'size_bytes': stat.st_size if path.is_file() else None,
            },
        )
    return info


def default_train_roots() -> list[RootSpec]:
    return [
        RootSpec(
            'h160_clean_train',
            DEFAULT_H160_ROOT / 'q1_train_pplx_candidate_root_h160_clean',
        ),
        RootSpec(
            'm160a_c6_official_train',
            DEFAULT_M160A_ROOT
            .with_name(DEFAULT_M160A_ROOT.name + '-candidate-rows'),
        ),
        RootSpec(
            'qa0_beir_train_generated',
            DEFAULT_OUTPUT_ROOT / 'data' / 'qa0_candidate_roots' / 'train',
        ),
    ]


def default_dev_roots() -> list[RootSpec]:
    return [
        RootSpec(
            'h160_clean_gate_dev',
            DEFAULT_H160_ROOT / 'q1_gate_dev_pplx_candidate_root_h160_clean',
        ),
        RootSpec(
            'm160a_c6_official_validation',
            DEFAULT_M160A_ROOT
            .with_name(DEFAULT_M160A_ROOT.name + '-eval-candidate-rows'),
        ),
        RootSpec(
            'qa0_beir_dev_generated',
            DEFAULT_OUTPUT_ROOT / 'data' / 'qa0_candidate_roots' / 'dev',
        ),
    ]


def default_heldout_roots() -> list[RootSpec]:
    return [
        RootSpec(
            'h160_clean_heldout',
            DEFAULT_H160_ROOT / 'q1_heldout_pplx_candidate_root_h160_clean',
        ),
    ]


def default_final_roots() -> list[RootSpec]:
    return [
        RootSpec(
            'qa0_beir_test_generated',
            DEFAULT_OUTPUT_ROOT / 'data' / 'qa0_candidate_roots' / 'test',
        ),
    ]


def existing_roots(specs: list[RootSpec]) -> tuple[list[RootSpec], list[dict[str, Any]]]:
    existing: list[RootSpec] = []
    missing: list[dict[str, Any]] = []
    for spec in specs:
        rows_path = spec.path / 'candidate_rows.jsonl'
        if rows_path.is_file() and rows_path.stat().st_size > 0:
            existing.append(spec)
        else:
            missing.append(
                {
                    'label': spec.label,
                    'path': str(spec.path),
                    'reason': f'missing or empty {rows_path}',
                },
            )
    return existing, missing


def row_is_diagnostic(row: dict[str, Any]) -> bool:
    haystack = ' '.join(
        str(row.get(key, ''))
        for key in ('id', 'row_category', 'source_family', 'split')
    ).lower()
    return any(token in haystack for token in DIAGNOSTIC_TOKENS)


def row_positive_count(row: dict[str, Any]) -> int:
    return sum(1 for value in row.get('labels') or [] if float(value) > 0.0)


def write_filtered_jsonl(
    *,
    source_roots: list[RootSpec],
    source_name: str,
    wanted_ids: set[str],
    output_path: Path,
) -> tuple[int, int]:
    seen: set[str] = set()
    scanned = 0
    with output_path.open('w', encoding='utf-8') as output:
        for spec in source_roots:
            path = spec.path / source_name
            if not path.is_file():
                continue
            for row in read_jsonl(path):
                scanned += 1
                row_id = str(row.get('id'))
                if row_id in seen or row_id not in wanted_ids:
                    continue
                output.write(json.dumps(row, sort_keys=True) + '\n')
                seen.add(row_id)
    return len(seen), scanned


def write_filtered_qrels(
    *,
    source_roots: list[RootSpec],
    wanted_queries: set[str],
    wanted_docs: set[str],
    output_path: Path,
) -> int:
    qrels: dict[str, dict[str, float]] = {}
    for spec in source_roots:
        path = spec.path / 'quality_qrels.json'
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding='utf-8'))
        for query_id, values in payload.items():
            query_id = str(query_id)
            if query_id not in wanted_queries:
                continue
            target = qrels.setdefault(query_id, {})
            for doc_id, score in values.items():
                doc_id = str(doc_id)
                if doc_id not in wanted_docs:
                    continue
                score_value = float(score)
                current = target.get(doc_id)
                if current is None or score_value > current:
                    target[doc_id] = score_value
    output_path.write_text(
        json.dumps(qrels, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    return sum(len(values) for values in qrels.values())


def write_empty_root(output_root: Path, *, role: str, missing: list[dict[str, Any]]) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / 'candidate_rows.jsonl').write_text('', encoding='utf-8')
    (output_root / 'documents.jsonl').write_text('', encoding='utf-8')
    (output_root / 'queries.jsonl').write_text('', encoding='utf-8')
    (output_root / 'quality_qrels.json').write_text('{}\n', encoding='utf-8')
    summary = {
        'candidate_rows': 0,
        'documents': 0,
        'generated_at': utc_now(),
        'input_roots': [],
        'label_count': 0,
        'missing_inputs': missing,
        'output_root': str(output_root),
        'qrels': 0,
        'queries': 0,
        'role': role,
    }
    write_json(output_root / 'm130_candidate_rows_summary.json', summary)
    write_json(output_root / 'qa_root_manifest.json', summary)
    return summary


def build_root(
    *,
    role: str,
    root_name: str,
    specs: list[RootSpec],
    output_data_root: Path,
    train_safe: bool,
    force: bool,
) -> dict[str, Any]:
    output_root = output_data_root / root_name
    if output_root.exists() and not force:
        manifest_path = output_root / 'qa_root_manifest.json'
        if manifest_path.is_file():
            return json.loads(manifest_path.read_text(encoding='utf-8'))
        raise FileExistsError(f'{output_root} exists; pass --force to rebuild')
    if output_root.exists():
        for path in ROOT_FILES + ('m130_candidate_rows_summary.json', 'qa_root_manifest.json'):
            target = output_root / path
            if target.exists() or target.is_symlink():
                target.unlink()
    output_root.mkdir(parents=True, exist_ok=True)

    source_roots, missing = existing_roots(specs)
    if not source_roots:
        return write_empty_root(output_root, role=role, missing=missing)

    query_ids: set[str] = set()
    doc_ids: set[str] = set()
    categories: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    rows = 0
    labels = 0
    no_positive_rows = 0
    diagnostic_only_count = 0
    excluded_non_train_rows = 0
    excluded_diagnostic_rows = 0
    min_candidate_len: int | None = None
    max_candidate_len = 0
    with (output_root / 'candidate_rows.jsonl').open('w', encoding='utf-8') as output:
        for spec in source_roots:
            for row in read_jsonl(spec.path / 'candidate_rows.jsonl'):
                row_split = str(row.get('split') or '')
                if train_safe and row_split and row_split != 'train':
                    excluded_non_train_rows += 1
                    continue
                if train_safe and row_is_diagnostic(row):
                    excluded_diagnostic_rows += 1
                    continue
                source_family = str(row.get('source_family') or spec.label)
                row['source_family'] = f'qa:{role}:{spec.label}:{source_family}'
                if not row.get('split'):
                    row['split'] = role
                positive_count = row_positive_count(row)
                if positive_count <= 0:
                    no_positive_rows += 1
                    continue
                if row_is_diagnostic(row):
                    diagnostic_only_count += 1
                candidate_doc_ids = [str(value) for value in row.get('candidate_doc_ids') or []]
                min_candidate_len = (
                    len(candidate_doc_ids)
                    if min_candidate_len is None
                    else min(min_candidate_len, len(candidate_doc_ids))
                )
                max_candidate_len = max(max_candidate_len, len(candidate_doc_ids))
                labels += positive_count
                rows += 1
                query_id = str(row.get('query_id'))
                query_ids.add(query_id)
                doc_ids.update(candidate_doc_ids)
                categories[str(row.get('row_category') or 'unknown')] += 1
                sources[spec.label] += 1
                splits[str(row.get('split') or 'unknown')] += 1
                output.write(json.dumps(row, sort_keys=True) + '\n')

    written_docs, scanned_docs = write_filtered_jsonl(
        source_roots=source_roots,
        source_name='documents.jsonl',
        wanted_ids=doc_ids,
        output_path=output_root / 'documents.jsonl',
    )
    written_queries, scanned_queries = write_filtered_jsonl(
        source_roots=source_roots,
        source_name='queries.jsonl',
        wanted_ids=query_ids,
        output_path=output_root / 'queries.jsonl',
    )
    qrel_pairs = write_filtered_qrels(
        source_roots=source_roots,
        wanted_queries=query_ids,
        wanted_docs=doc_ids,
        output_path=output_root / 'quality_qrels.json',
    )
    missing_docs = len(doc_ids) - written_docs
    missing_queries = len(query_ids) - written_queries
    summary = {
        'candidate_rows': rows,
        'categories': dict(categories.most_common()),
        'diagnostic_only_count': diagnostic_only_count,
        'documents': written_docs,
        'excluded_diagnostic_rows': excluded_diagnostic_rows,
        'excluded_non_train_rows': excluded_non_train_rows,
        'generated_at': utc_now(),
        'input_roots': [
            {'label': spec.label, 'path': str(spec.path)}
            for spec in source_roots
        ],
        'label_count': labels,
        'max_candidate_len': max_candidate_len,
        'min_candidate_len': min_candidate_len or 0,
        'missing_documents': missing_docs,
        'missing_inputs': missing,
        'missing_queries': missing_queries,
        'no_positive_rows_skipped': no_positive_rows,
        'output_root': str(output_root),
        'qrels': qrel_pairs,
        'queries': written_queries,
        'role': role,
        'scanned_documents': scanned_docs,
        'scanned_queries': scanned_queries,
        'source_counts': dict(sources.most_common()),
        'split_counts': dict(splits.most_common()),
        'train_safe_filters_enabled': bool(train_safe),
    }
    write_json(output_root / 'm130_candidate_rows_summary.json', summary)
    write_json(output_root / 'qa_root_manifest.json', summary)
    if missing_docs or missing_queries:
        raise RuntimeError(
            f'{role} root missing embeddings: docs={missing_docs} '
            f'queries={missing_queries}',
        )
    return summary


def load_query_ids(root_manifest: dict[str, Any], data_root: Path) -> set[str]:
    path = Path(str(root_manifest.get('output_root') or data_root))
    queries_path = path / 'queries.jsonl'
    if not queries_path.is_file():
        return set()
    return {str(row.get('id')) for row in read_jsonl(queries_path)}


def baseline_manifest() -> dict[str, Any]:
    return {
        key: {
            **value,
            'path_info': path_info(Path(str(value['path']))),
        }
        for key, value in DEFAULT_BASELINES.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Build Qa sparse-dot-first data roots and Qa0 manifests.',
    )
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--train-root', action='append', default=[])
    parser.add_argument('--dev-root', action='append', default=[])
    parser.add_argument('--heldout-root', action='append', default=[])
    parser.add_argument('--final-root', action='append', default=[])
    parser.add_argument('--diagnostic-root', action='append', default=[])
    parser.add_argument('--pair-root', action='append', default=[])
    parser.add_argument(
        '--root-version',
        default='v1',
        help='Suffix used for generated Qa root and manifest names, e.g. v1 or v2.',
    )
    parser.add_argument('--no-default-roots', action='store_true')
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def specs_from_args(
    values: list[str],
    defaults: list[RootSpec],
    *,
    use_defaults: bool,
) -> list[RootSpec]:
    specs = list(defaults) if use_defaults else []
    specs.extend(parse_root_spec(value) for value in values)
    return specs


def main() -> int:
    args = parse_args()
    output_root: Path = args.output_root
    data_root = output_root / 'data'
    manifest_root = output_root / 'manifests'
    data_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)
    use_defaults = not bool(args.no_default_roots)
    version = str(args.root_version).strip()
    if not version or any(ch in version for ch in '/\\: '):
        raise ValueError(f'invalid --root-version: {args.root_version!r}')

    train_key = f'qa_train_root_{version}'
    pair_key = f'qa_pair_root_{version}'
    diagnostic_key = f'qa_diagnostic_root_{version}'
    dev_key = f'qa_dev_proxy_{version}'
    heldout_key = f'qa_heldout_fullcorpus_proxy_{version}'
    final_key = f'qa_final_cached_gate_{version}'

    roots = {
        train_key: build_root(
            role='train',
            root_name=train_key,
            specs=specs_from_args(
                args.train_root,
                default_train_roots(),
                use_defaults=use_defaults,
            ),
            output_data_root=data_root,
            train_safe=True,
            force=bool(args.force),
        ),
        pair_key: build_root(
            role='pair',
            root_name=pair_key,
            specs=specs_from_args(args.pair_root, [], use_defaults=False),
            output_data_root=data_root,
            train_safe=True,
            force=bool(args.force),
        ),
        diagnostic_key: build_root(
            role='diagnostic',
            root_name=diagnostic_key,
            specs=specs_from_args(args.diagnostic_root, [], use_defaults=False),
            output_data_root=data_root,
            train_safe=False,
            force=bool(args.force),
        ),
        dev_key: build_root(
            role='dev_proxy',
            root_name=dev_key,
            specs=specs_from_args(
                args.dev_root,
                default_dev_roots(),
                use_defaults=use_defaults,
            ),
            output_data_root=data_root,
            train_safe=False,
            force=bool(args.force),
        ),
        heldout_key: build_root(
            role='heldout',
            root_name=heldout_key,
            specs=specs_from_args(
                args.heldout_root,
                default_heldout_roots(),
                use_defaults=use_defaults,
            ),
            output_data_root=data_root,
            train_safe=False,
            force=bool(args.force),
        ),
        final_key: build_root(
            role='final',
            root_name=final_key,
            specs=specs_from_args(
                args.final_root,
                default_final_roots(),
                use_defaults=use_defaults,
            ),
            output_data_root=data_root,
            train_safe=False,
            force=bool(args.force),
        ),
    }

    query_sets = {
        key: load_query_ids(value, data_root)
        for key, value in roots.items()
    }
    leakage = {
        'train_dev_query_overlap_count': len(
            query_sets[train_key] & query_sets[dev_key],
        ),
        'train_heldout_query_overlap_count': len(
            query_sets[train_key] & query_sets[heldout_key],
        ),
        'train_final_test_overlap_count': len(
            query_sets[train_key] & query_sets[final_key],
        ),
        'diagnostic_only_count_in_train_root': int(
            roots[train_key].get('diagnostic_only_count', 0),
        ),
        'pair_loss_default_enabled': False,
    }

    common = {
        'generated_at': utc_now(),
        'output_root': str(output_root),
        'plan': 'Qa sparse-dot-first executable plan',
        'root_version': version,
    }
    manifests = {
        f'qa0_frozen_baseline_manifest_{version}.yaml': {
            **common,
            'baselines': baseline_manifest(),
        },
        f'qa0_eval_manifest_{version}.yaml': {
            **common,
            'eval_roots': {
                'dev_proxy': roots[dev_key]['output_root'],
                'heldout_proxy': roots[heldout_key]['output_root'],
                'final_cached_gate': roots[final_key]['output_root'],
            },
            'metrics': [
                'R@100',
                'MRR@20',
                'NDCG@10',
                'MAP@100',
                'first_positive_top20',
                'first_positive_top100',
                'positive_posting_inclusion@100',
                'positive_posting_inclusion@1000',
            ],
        },
        f'qa0_scorer_manifest_{version}.yaml': {
            **common,
            'primary': {
                'primary_loss_score': 'semantic',
                'row_norm': 'row_minmax_current_codepath',
                'sae_score_mode': 'sparse_dot',
            },
            'diagnostic': ['reconstruction_dot_offline_pending'],
            'secondary': [
                'latent_bm25_binary_raw_l0_b0',
                'm310_latent_plus_sparse_dot',
            ],
            'deployment': ['BM25_plus_sparse_dot_fusion'],
        },
        f'qa0_active_profile_manifest_{version}.yaml': {
            **common,
            'primary': {'query_top_k': 96, 'doc_top_k': 192},
            'compression_probe': {'query_top_k': 64, 'doc_top_k': 96},
            'probes': [
                {'query_top_k': 32, 'doc_top_k': 48},
                {'query_top_k': 128, 'doc_top_k': 256},
            ],
        },
        f'qa0_data_split_manifest_{version}.yaml': {
            **common,
            'leakage': leakage,
            'roots': roots,
        },
        f'qa0_train_root_manifest_{version}.yaml': {
            **common,
            'leakage': leakage,
            'root': roots[train_key],
        },
        f'qa0_pair_root_manifest_{version}.yaml': {
            **common,
            'pair_loss_default_enabled': False,
            'root': roots[pair_key],
        },
        f'qa0_diagnostic_root_manifest_{version}.yaml': {
            **common,
            'root': roots[diagnostic_key],
        },
        f'qa0_dev_proxy_manifest_{version}.yaml': {
            **common,
            'root': roots[dev_key],
        },
        f'qa0_heldout_proxy_manifest_{version}.yaml': {
            **common,
            'root': roots[heldout_key],
        },
        f'qa0_final_cached_gate_manifest_{version}.yaml': {
            **common,
            'root': roots[final_key],
        },
    }
    for name, payload in manifests.items():
        write_yaml(manifest_root / name, payload)
    write_json(
        manifest_root / f'qa0_manifest_index_{version}.json',
        {
            **common,
            'leakage': leakage,
            'manifests': sorted(manifests),
            'roots': roots,
        },
    )
    print(
        json.dumps(
            {
                'leakage': leakage,
                'manifest_root': str(manifest_root),
                'ok': (
                    leakage['train_dev_query_overlap_count'] == 0
                    and leakage['train_heldout_query_overlap_count'] == 0
                    and leakage['train_final_test_overlap_count'] == 0
                    and leakage['diagnostic_only_count_in_train_root'] == 0
                    and not leakage['pair_loss_default_enabled']
                ),
                'roots': {
                    key: {
                        'candidate_rows': value.get('candidate_rows', 0),
                        'output_root': value.get('output_root'),
                    }
                    for key, value in roots.items()
                },
            },
            indent=2,
            sort_keys=True,
        ),
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
