#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence


DEFAULT_EVAL_ROOT = Path(
    '/home/huoju/leask/runs/ii42-m160a-p1-hardrows-v2-eval-candidate-rows',
)
DEFAULT_TARGET_JSONL = Path(
    '/home/huoju/leask/runs/ii42-m160a-next-q0-stage3-targets-v1'
    '/harddev/stage3_q0_targets.jsonl',
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            'Bounded Stage-4 E1 diagnostics for Q0 query-adapter checkpoints. '
            'Compares each checkpoint against its zero-adapter base query SAE '
            'and writes add-rank/gap, paired add/drop, robust ratio, and '
            'gate/delta JSON summaries.'
        ),
    )
    parser.add_argument('--eval-root', type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument('--target-jsonl', type=Path, default=DEFAULT_TARGET_JSONL)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--checkpoint',
        action='append',
        default=[],
        help=(
            'Checkpoint spec label=/path/to/checkpoint.pt. Repeatable. If no '
            'label is supplied, the file stem is used.'
        ),
    )
    parser.add_argument(
        '--run-dir',
        type=Path,
        action='append',
        default=[],
        help='Optional Q0 run directory used with --step to resolve checkpoints.',
    )
    parser.add_argument(
        '--step',
        action='append',
        default=[],
        help=(
            'Checkpoint step to resolve under each --run-dir. Accepts integers '
            'or "best". Repeatable.'
        ),
    )
    parser.add_argument('--candidate-k', type=int, default=160)
    parser.add_argument('--max-eval-rows', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--seed', type=int, default=4302)
    parser.add_argument('--device', default='cuda')
    parser.add_argument(
        '--feature-k',
        type=int,
        default=0,
        help='Top-k boundary for add/drop gap diagnostics; default uses checkpoint config.',
    )
    parser.add_argument(
        '--rank-cutoff',
        type=int,
        action='append',
        default=[],
        help='Rank cutoff for add movement summaries. Repeatable.',
    )
    parser.add_argument('--ratio-eps', type=float, default=1.0e-8)
    parser.add_argument(
        '--trim-fraction',
        type=float,
        default=0.10,
        help='Upper-tail fraction excluded from trimmed ratio/log-ratio means.',
    )
    parser.add_argument('--max-ratio-row-ids', type=int, default=10)
    parser.add_argument('--random-atom-count', type=int, default=32)
    parser.add_argument(
        '--include-row-details',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Include bounded per-row add/drop rank diagnostics in the output JSON.',
    )
    parser.add_argument(
        '--max-row-details',
        type=int,
        default=0,
        help='Maximum row detail records to write; 0 writes all evaluated rows.',
    )
    return parser.parse_args()


def parse_checkpoint_specs(
    raw_specs: Sequence[str],
    *,
    run_dirs: Sequence[Path],
    steps: Sequence[str],
) -> list[tuple[str, Path]]:
    specs: list[tuple[str, Path]] = []
    for raw in raw_specs:
        if '=' in raw:
            label, path_raw = raw.split('=', 1)
            label = label.strip()
            path = Path(path_raw).expanduser()
        else:
            path = Path(raw).expanduser()
            label = path.stem
        if not label:
            raise ValueError(f'empty checkpoint label in spec: {raw!r}')
        specs.append((label, path))

    for run_dir in run_dirs:
        if not steps:
            raise ValueError('--run-dir requires at least one --step')
        for step in steps:
            path = resolve_run_step_checkpoint(run_dir.expanduser(), step)
            label = f'{run_dir.name}:{step_label(step)}'
            specs.append((label, path))

    labels = [label for label, _ in specs]
    if len(labels) != len(set(labels)):
        raise ValueError(f'duplicate checkpoint labels: {labels}')
    if not specs:
        raise ValueError('provide at least one --checkpoint or --run-dir/--step')
    return specs


def step_label(raw_step: str) -> str:
    step = str(raw_step).strip().lower()
    if step == 'best':
        return 'best'
    return f'step{int(step)}'


def resolve_run_step_checkpoint(run_dir: Path, raw_step: str) -> Path:
    step = str(raw_step).strip().lower()
    if step == 'best':
        candidates = [
            run_dir / 'bm25sae_q0_best.pt',
            run_dir / 'bm25sae_stageb_best.pt',
            run_dir / 'best.pt',
        ]
    else:
        value = int(step)
        candidates = [
            run_dir / f'bm25sae_q0_step{value}.pt',
            run_dir / f'bm25sae_q0_step{value:04d}.pt',
            run_dir / f'bm25sae_stageb_step{value}.pt',
            run_dir / f'checkpoint_step{value}.pt',
            run_dir / f'step{value}.pt',
        ]
    for path in candidates:
        if path.exists():
            return path
    tried = ', '.join(str(path) for path in candidates)
    raise FileNotFoundError(f'could not resolve checkpoint for {run_dir} {raw_step!r}; tried {tried}')


def load_runtime_deps() -> SimpleNamespace:
    import torch

    from research_sae_common import write_json
    from research_sae_m109_diffsae_aligned_train import load_candidate_bank, rank_metrics
    from research_sae_m130_bm25sae_stage_b_train import build_retriever, final_bm25_sae_scores
    from research_sae_p1_qasym_diagnose import (
        checkpoint_args,
        first_relevant_rank,
        fusion_config,
    )
    from research_sae_query_adapter import QueryAdapterSAE
    from research_sae_query_adapter_q0_train import atom_ids, indexed_records, load_targets

    return SimpleNamespace(
        QueryAdapterSAE=QueryAdapterSAE,
        atom_ids=atom_ids,
        build_retriever=build_retriever,
        checkpoint_args=checkpoint_args,
        final_bm25_sae_scores=final_bm25_sae_scores,
        first_relevant_rank=first_relevant_rank,
        fusion_config=fusion_config,
        indexed_records=indexed_records,
        load_candidate_bank=load_candidate_bank,
        load_targets=load_targets,
        rank_metrics=rank_metrics,
        torch=torch,
        write_json=write_json,
    )


def log(message: str) -> None:
    print(f'[q0_diagnose] {message}', flush=True)


def jsonable_config_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable_config_value(item) for item in value]
    return value


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in {'1', 'true', 'yes', 'on'}


def build_current_args(deps: SimpleNamespace, path: Path, payload: dict[str, Any]) -> argparse.Namespace:
    args = deps.checkpoint_args(path, payload)
    args.ignore_init_adapter_state = False
    return args


def build_base_args(deps: SimpleNamespace, path: Path, payload: dict[str, Any]) -> argparse.Namespace:
    args = deps.checkpoint_args(path, payload)
    args.ignore_init_adapter_state = True
    args.query_adapter_init_std = 0.0
    return args


def checkpoint_step(payload: dict[str, Any]) -> int | None:
    event = payload.get('best_event') or {}
    step = event.get('step')
    if step is None:
        return None
    return int(step)


def infer_feature_k(
    *,
    cli_feature_k: int,
    payload: dict[str, Any],
    retriever: Any,
) -> int:
    if int(cli_feature_k) > 0:
        return int(cli_feature_k)
    config = payload.get('config') or {}
    value = config.get('feature_k')
    if value is not None:
        return int(value)
    query_sae = getattr(retriever, 'query_sae', None)
    fixed_k = getattr(query_sae, 'fixed_k', None)
    if fixed_k is not None:
        return int(fixed_k)
    return 96


def rank_cutoffs(*, args: argparse.Namespace, feature_k: int, n_features: int) -> list[int]:
    raw = args.rank_cutoff or [2048, 1024, 512, 256, 128, int(feature_k)]
    output: list[int] = []
    seen: set[int] = set()
    for value in raw:
        cutoff = min(max(1, int(value)), int(n_features))
        if cutoff in seen:
            continue
        output.append(cutoff)
        seen.add(cutoff)
    return output


def dense_rank_lookup(activations: Any) -> Any:
    order = activations.argsort(dim=-1, descending=True)
    ranks = order.new_empty(order.shape)
    values = torch.arange(1, order.size(1) + 1, device=order.device, dtype=order.dtype)
    ranks.scatter_(1, order, values.view(1, -1).expand_as(order))
    return ranks


def summary_1d(values: Sequence[float] | Any) -> dict[str, float]:
    tensor = to_1d_float_tensor(values)
    if int(tensor.numel()) == 0:
        return {
            'max': 0.0,
            'mean': 0.0,
            'median': 0.0,
            'min': 0.0,
            'p10': 0.0,
            'p50': 0.0,
            'p75': 0.0,
            'p90': 0.0,
            'p95': 0.0,
            'std': 0.0,
        }
    return {
        'max': float(tensor.max()),
        'mean': float(tensor.mean()),
        'median': float(tensor.quantile(0.50)),
        'min': float(tensor.min()),
        'p10': float(tensor.quantile(0.10)),
        'p50': float(tensor.quantile(0.50)),
        'p75': float(tensor.quantile(0.75)),
        'p90': float(tensor.quantile(0.90)),
        'p95': float(tensor.quantile(0.95)),
        'std': float(tensor.std(unbiased=False)) if tensor.numel() > 1 else 0.0,
    }


def to_1d_float_tensor(values: Sequence[float] | Any) -> Any:
    if hasattr(values, 'detach'):
        return values.detach().float().cpu().flatten()
    return torch.tensor(list(values), dtype=torch.float32).flatten()


def trimmed_mean(values: Sequence[float] | Any, *, trim_fraction: float) -> float:
    tensor = to_1d_float_tensor(values)
    count = int(tensor.numel())
    if count == 0:
        return 0.0
    keep = max(1, int(round(count * (1.0 - max(0.0, min(0.95, float(trim_fraction)))))))
    sorted_values = tensor.sort().values
    return float(sorted_values[:keep].mean())


def robust_ratio_summary(
    *,
    row_ids: Sequence[str],
    positive: Sequence[float],
    hard_negative: Sequence[float],
    ratio: Sequence[float],
    log_ratio: Sequence[float],
    trim_fraction: float,
    max_row_ids: int,
) -> dict[str, Any]:
    ratio_tensor = to_1d_float_tensor(ratio)
    positive_tensor = to_1d_float_tensor(positive)
    hard_negative_tensor = to_1d_float_tensor(hard_negative)
    ratio_stats = summary_1d(ratio)
    ratio_trimmed = trimmed_mean(ratio, trim_fraction=trim_fraction)
    log_ratio_stats = summary_1d(log_ratio)
    log_ratio_trimmed = trimmed_mean(log_ratio, trim_fraction=trim_fraction)
    order = ratio_tensor.argsort(descending=True)
    max_rows: list[dict[str, Any]] = []
    for offset in order[: max(0, int(max_row_ids))].tolist():
        max_rows.append(
            {
                'hard_negative_contrib': float(hard_negative_tensor[offset]),
                'positive_contrib': float(positive_tensor[offset]),
                'ratio': float(ratio_tensor[offset]),
                'row_id': str(row_ids[offset]),
            },
        )
    return {
        'hard_negative_contrib': summary_1d(hard_negative),
        'log_ratio': {
            **log_ratio_stats,
            'trimmed_mean_90': log_ratio_trimmed,
        },
        'log_ratio_trimmed_mean_90': log_ratio_trimmed,
        'max_ratio_row_ids': max_rows,
        'positive_contrib': summary_1d(positive),
        'ratio': {
            **ratio_stats,
            'trimmed_mean_90': ratio_trimmed,
        },
        'ratio_median': ratio_stats['median'],
        'ratio_p75': ratio_stats['p75'],
        'ratio_p90': ratio_stats['p90'],
        'ratio_p95': ratio_stats['p95'],
        'ratio_trimmed_mean_90': ratio_trimmed,
    }


def rate(count: int, total: int) -> float:
    return float(count) / max(1, int(total))


def safe_atoms(atoms: Sequence[int], n_features: int) -> list[int]:
    return [int(atom) for atom in atoms if 0 <= int(atom) < int(n_features)]


def gather_tensor_values(row: Any, atoms: Sequence[int], n_features: int) -> list[float]:
    valid = safe_atoms(atoms, n_features)
    if not valid:
        return []
    return [float(row[int(atom)]) for atom in valid]


def adapter_delta_and_gate(
    *,
    deps: SimpleNamespace,
    retriever: Any,
    query: Any,
) -> tuple[Any | None, Any | None]:
    query_sae = getattr(retriever, 'query_sae', None)
    if not isinstance(query_sae, deps.QueryAdapterSAE):
        return None, None
    base_preactivations = query_sae.base_sae.encoder(query)
    adapted_preactivations = query_sae.adapter(query, base_preactivations)
    delta = adapted_preactivations - base_preactivations
    gate_layer = getattr(query_sae.adapter, 'gate', None)
    gate = None
    if gate_layer is not None:
        gate = torch.sigmoid(gate_layer(query)).flatten()
    return delta, gate


def hard_negative_index(labels: Any, scores: Any) -> int:
    masked = scores.masked_fill(labels.to(scores.device) > 0.0, -1.0e9)
    return int(masked.argmax().detach().cpu())


def row_pair_need(record: dict[str, Any], add_atoms: Sequence[int], drop_atoms: Sequence[int]) -> int:
    if not add_atoms or not drop_atoms:
        return 0
    raw = int(record.get('train_m') or len(add_atoms) or 0)
    return min(max(1, raw), len(add_atoms), len(drop_atoms))


def finalize_add_rank_summary(
    *,
    accumulator: dict[str, Any],
    cutoffs: Sequence[int],
    rows: int,
) -> dict[str, Any]:
    entered: dict[str, Any] = {}
    for cutoff in cutoffs:
        key = str(int(cutoff))
        after_atoms = int(accumulator['entered_after_atoms'].get(key, 0))
        before_atoms = int(accumulator['entered_before_atoms'].get(key, 0))
        newly_atoms = int(accumulator['newly_entered_atoms'].get(key, 0))
        after_rows = int(accumulator['entered_after_rows'].get(key, 0))
        newly_rows = int(accumulator['newly_entered_rows'].get(key, 0))
        entered[f'top{key}'] = {
            'atoms_after': after_atoms,
            'atoms_before': before_atoms,
            'atoms_newly_entered': newly_atoms,
            'rows_after': after_rows,
            'rows_after_rate': rate(after_rows, rows),
            'rows_newly_entered': newly_rows,
            'rows_newly_entered_rate': rate(newly_rows, rows),
        }
    add_atoms_total = int(accumulator['add_atoms_total'])
    improved_atoms = int(accumulator['rank_improved_atoms'])
    improved_rows = int(accumulator['rank_improved_rows'])
    return {
        'add_atoms_total': add_atoms_total,
        'add_gap_after': summary_1d(accumulator['gap_after']),
        'add_gap_before': summary_1d(accumulator['gap_before']),
        'add_gap_delta_before_minus_after': summary_1d(accumulator['gap_delta']),
        'add_rank_after': summary_1d(accumulator['rank_after']),
        'add_rank_before': summary_1d(accumulator['rank_before']),
        'add_rank_delta_before_minus_after': summary_1d(accumulator['rank_delta']),
        'add_rank_improved_atoms': improved_atoms,
        'add_rank_improved_atom_rate': rate(improved_atoms, add_atoms_total),
        'add_rank_improved_rows': improved_rows,
        'add_rank_improved_row_rate': rate(improved_rows, rows),
        'entered_rank_cutoffs': entered,
        'rows_with_add_atoms': int(accumulator['rows_with_add_atoms']),
    }


def evaluate_checkpoint(
    *,
    deps: SimpleNamespace,
    label: str,
    path: Path,
    payload: dict[str, Any],
    bank: Any,
    positions: Any,
    records: Sequence[dict[str, Any]],
    args: argparse.Namespace,
    device: Any,
) -> dict[str, Any]:
    current_args = build_current_args(deps, path, payload)
    base_args = build_base_args(deps, path, payload)
    current_retriever = deps.build_retriever(args=current_args, device=device)
    base_retriever = deps.build_retriever(args=base_args, device=device)
    current_retriever.eval()
    base_retriever.eval()
    fusion = deps.fusion_config(payload, device)
    feature_k = infer_feature_k(
        cli_feature_k=int(args.feature_k),
        payload=payload,
        retriever=current_retriever,
    )
    n_features = int(getattr(current_retriever.query_sae, 'n_features'))
    cutoffs = rank_cutoffs(args=args, feature_k=feature_k, n_features=n_features)
    random_generator = torch.Generator()
    random_generator.manual_seed(int(args.seed))

    add_accumulator: dict[str, Any] = {
        'add_atoms_total': 0,
        'entered_after_atoms': {},
        'entered_after_rows': {},
        'entered_before_atoms': {},
        'gap_after': [],
        'gap_before': [],
        'gap_delta': [],
        'newly_entered_atoms': {},
        'newly_entered_rows': {},
        'rank_after': [],
        'rank_before': [],
        'rank_delta': [],
        'rank_improved_atoms': 0,
        'rank_improved_rows': 0,
        'rows_with_add_atoms': 0,
    }
    paired = {
        'add_only_success': 0,
        'drop_only_success': 0,
        'neither_success': 0,
        'paired_success': 0,
        'rows': 0,
    }
    active = {
        'add_active_after': [],
        'add_active_before': [],
        'drop_active_after': [],
        'drop_active_before': [],
        'drop_removed': [],
        'positive_overlap_after': [],
        'positive_overlap_before': [],
    }
    gate_delta = {
        'delta_logit_norm': [],
        'delta_logit_on_add_atoms': [],
        'delta_logit_on_drop_atoms': [],
        'delta_logit_on_random_atoms': [],
        'gate': [],
        'rows_with_gate': 0,
    }
    ratio_rows = {
        'base_hard_negative': [],
        'base_log_ratio': [],
        'base_positive': [],
        'base_ratio': [],
        'current_hard_negative': [],
        'current_log_ratio': [],
        'current_positive': [],
        'current_ratio': [],
        'row_ids': [],
    }
    row_details: list[dict[str, Any]] = []
    base_sae_chunks: list[Any] = []
    current_sae_chunks: list[Any] = []
    base_final_chunks: list[Any] = []
    current_final_chunks: list[Any] = []

    with torch.no_grad():
        for start in range(0, int(positions.numel()), int(args.batch_size)):
            stop = min(start + int(args.batch_size), int(positions.numel()))
            batch_positions = positions[start:stop]
            batch_records = records[start:stop]
            query = bank.query_embeddings[batch_positions].to(device)
            docs = bank.doc_embeddings[batch_positions].to(device)
            labels = bank.labels[batch_positions].to(device)
            bm25 = bank.bm25_scores[batch_positions].to(device)

            base_out = base_retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='hard',
                retrieval_mode='hard',
            )
            current_out = current_retriever(
                query_emb=query,
                doc_embs=docs,
                feature_mode='hard',
                retrieval_mode='hard',
            )
            base_final = deps.final_bm25_sae_scores(
                base_out.scores,
                bm25,
                sae_scale=fusion['sae_scale'],
                bm25_scale=fusion['bm25_scale'],
                normalize_sae=bool(fusion['normalize_sae']),
                bm25_mode=str(fusion['bm25_mode']),
            )
            current_final = deps.final_bm25_sae_scores(
                current_out.scores,
                bm25,
                sae_scale=fusion['sae_scale'],
                bm25_scale=fusion['bm25_scale'],
                normalize_sae=bool(fusion['normalize_sae']),
                bm25_mode=str(fusion['bm25_mode']),
            )
            base_sae_chunks.append(base_out.scores.detach().cpu())
            current_sae_chunks.append(current_out.scores.detach().cpu())
            base_final_chunks.append(base_final.detach().cpu())
            current_final_chunks.append(current_final.detach().cpu())

            base_ranks = dense_rank_lookup(base_out.query.activations).detach().cpu()
            current_ranks = dense_rank_lookup(current_out.query.activations).detach().cpu()
            base_query_mask = (base_out.query.mask.detach().cpu() > 0.0)
            current_query_mask = (current_out.query.mask.detach().cpu() > 0.0)
            base_doc_mask = (base_out.docs.mask.detach().cpu() > 0.0)
            current_doc_mask = (current_out.docs.mask.detach().cpu() > 0.0)
            delta, gate = adapter_delta_and_gate(
                deps=deps,
                retriever=current_retriever,
                query=query,
            )
            delta_cpu = None if delta is None else delta.detach().cpu()
            if gate is not None:
                gate_delta['gate'].extend(float(value) for value in gate.detach().cpu().tolist())
                gate_delta['rows_with_gate'] += int(gate.numel())

            if delta_cpu is not None:
                gate_delta['delta_logit_norm'].extend(
                    float(value)
                    for value in delta_cpu.float().norm(dim=-1).tolist()
                )
                random_count = max(0, int(args.random_atom_count))
                if random_count > 0:
                    random_atoms = torch.randint(
                        low=0,
                        high=n_features,
                        size=(stop - start, random_count),
                        generator=random_generator,
                    )
                    random_values = delta_cpu.gather(1, random_atoms)
                    gate_delta['delta_logit_on_random_atoms'].extend(
                        float(value)
                        for value in random_values.flatten().tolist()
                    )

            for local, record in enumerate(batch_records):
                position = int(batch_positions[local])
                row_id = str(record.get('row_id') or bank.row_ids[position])
                ratio_rows['row_ids'].append(row_id)
                add_atoms = safe_atoms(deps.atom_ids(record, 'add_atoms'), n_features)
                drop_atoms = safe_atoms(deps.atom_ids(record, 'drop_atoms'), n_features)
                add_accumulator['add_atoms_total'] += len(add_atoms)
                if add_atoms:
                    add_accumulator['rows_with_add_atoms'] += 1

                row_add_details: list[dict[str, Any]] = []
                add_enter_after = 0
                add_enter_before = 0
                add_improved = 0
                newly_enter_by_cutoff: dict[int, int] = {}
                entered_after_by_cutoff: dict[int, int] = {}
                entered_before_by_cutoff: dict[int, int] = {}
                for atom in add_atoms:
                    rank_before = int(base_ranks[local, atom])
                    rank_after = int(current_ranks[local, atom])
                    gap_before = max(0, rank_before - int(feature_k))
                    gap_after = max(0, rank_after - int(feature_k))
                    rank_delta = rank_before - rank_after
                    gap_delta = gap_before - gap_after
                    add_accumulator['rank_before'].append(float(rank_before))
                    add_accumulator['rank_after'].append(float(rank_after))
                    add_accumulator['rank_delta'].append(float(rank_delta))
                    add_accumulator['gap_before'].append(float(gap_before))
                    add_accumulator['gap_after'].append(float(gap_after))
                    add_accumulator['gap_delta'].append(float(gap_delta))
                    add_improved += int(rank_after < rank_before)
                    add_enter_before += int(rank_before <= feature_k)
                    add_enter_after += int(rank_after <= feature_k)
                    for cutoff in cutoffs:
                        before_hit = rank_before <= cutoff
                        after_hit = rank_after <= cutoff
                        entered_before_by_cutoff[cutoff] = (
                            entered_before_by_cutoff.get(cutoff, 0) + int(before_hit)
                        )
                        entered_after_by_cutoff[cutoff] = (
                            entered_after_by_cutoff.get(cutoff, 0) + int(after_hit)
                        )
                        newly_enter_by_cutoff[cutoff] = (
                            newly_enter_by_cutoff.get(cutoff, 0)
                            + int((not before_hit) and after_hit)
                        )
                    row_add_details.append(
                        {
                            'atom': int(atom),
                            'gap_after': int(gap_after),
                            'gap_before': int(gap_before),
                            'gap_delta_before_minus_after': int(gap_delta),
                            'rank_after': int(rank_after),
                            'rank_before': int(rank_before),
                            'rank_delta_before_minus_after': int(rank_delta),
                        },
                    )
                add_accumulator['rank_improved_atoms'] += int(add_improved)
                if add_improved > 0:
                    add_accumulator['rank_improved_rows'] += 1
                for cutoff in cutoffs:
                    key = str(int(cutoff))
                    before_count = entered_before_by_cutoff.get(cutoff, 0)
                    after_count = entered_after_by_cutoff.get(cutoff, 0)
                    newly_count = newly_enter_by_cutoff.get(cutoff, 0)
                    add_accumulator['entered_before_atoms'][key] = (
                        add_accumulator['entered_before_atoms'].get(key, 0) + before_count
                    )
                    add_accumulator['entered_after_atoms'][key] = (
                        add_accumulator['entered_after_atoms'].get(key, 0) + after_count
                    )
                    add_accumulator['newly_entered_atoms'][key] = (
                        add_accumulator['newly_entered_atoms'].get(key, 0) + newly_count
                    )
                    if after_count > 0:
                        add_accumulator['entered_after_rows'][key] = (
                            add_accumulator['entered_after_rows'].get(key, 0) + 1
                        )
                    if newly_count > 0:
                        add_accumulator['newly_entered_rows'][key] = (
                            add_accumulator['newly_entered_rows'].get(key, 0) + 1
                        )

                drop_active_before = sum(int(base_ranks[local, atom] <= feature_k) for atom in drop_atoms)
                drop_active_after = sum(int(current_ranks[local, atom] <= feature_k) for atom in drop_atoms)
                drop_removed = sum(
                    int(base_ranks[local, atom] <= feature_k and current_ranks[local, atom] > feature_k)
                    for atom in drop_atoms
                )
                active['add_active_before'].append(float(add_enter_before))
                active['add_active_after'].append(float(add_enter_after))
                active['drop_active_before'].append(float(drop_active_before))
                active['drop_active_after'].append(float(drop_active_after))
                active['drop_removed'].append(float(drop_removed))

                pos_idx = int(bank.positive_index[position])
                base_overlap = int((base_query_mask[local] & base_doc_mask[local, pos_idx]).sum())
                current_overlap = int((current_query_mask[local] & current_doc_mask[local, pos_idx]).sum())
                active['positive_overlap_before'].append(float(base_overlap))
                active['positive_overlap_after'].append(float(current_overlap))

                labels_row = labels[local]
                base_neg_idx = hard_negative_index(labels_row, base_out.scores[local])
                current_neg_idx = hard_negative_index(labels_row, current_out.scores[local])
                base_pos = max(float(base_out.scores[local, pos_idx].detach().cpu()), float(args.ratio_eps))
                base_neg = max(float(base_out.scores[local, base_neg_idx].detach().cpu()), float(args.ratio_eps))
                current_pos = max(float(current_out.scores[local, pos_idx].detach().cpu()), float(args.ratio_eps))
                current_neg = max(float(current_out.scores[local, current_neg_idx].detach().cpu()), float(args.ratio_eps))
                ratio_rows['base_positive'].append(base_pos)
                ratio_rows['base_hard_negative'].append(base_neg)
                ratio_rows['base_ratio'].append(base_neg / base_pos)
                ratio_rows['base_log_ratio'].append(float(torch.log(torch.tensor(base_neg / base_pos))))
                ratio_rows['current_positive'].append(current_pos)
                ratio_rows['current_hard_negative'].append(current_neg)
                ratio_rows['current_ratio'].append(current_neg / current_pos)
                ratio_rows['current_log_ratio'].append(float(torch.log(torch.tensor(current_neg / current_pos))))

                need = row_pair_need(record, add_atoms, drop_atoms)
                add_success = bool(need > 0 and add_enter_after >= need)
                drop_success = bool(need > 0 and drop_removed >= need)
                paired['rows'] += 1
                if add_success and drop_success:
                    paired['paired_success'] += 1
                elif add_success:
                    paired['add_only_success'] += 1
                elif drop_success:
                    paired['drop_only_success'] += 1
                else:
                    paired['neither_success'] += 1

                if delta_cpu is not None:
                    gate_delta['delta_logit_on_add_atoms'].extend(
                        gather_tensor_values(delta_cpu[local], add_atoms, n_features),
                    )
                    gate_delta['delta_logit_on_drop_atoms'].extend(
                        gather_tensor_values(delta_cpu[local], drop_atoms, n_features),
                    )

                if bool(args.include_row_details):
                    if int(args.max_row_details) <= 0 or len(row_details) < int(args.max_row_details):
                        row_details.append(
                            {
                                'add_active_after': int(add_enter_after),
                                'add_active_before': int(add_enter_before),
                                'add_atoms': row_add_details,
                                'add_rank_improved_count': int(add_improved),
                                'drop_active_after': int(drop_active_after),
                                'drop_active_before': int(drop_active_before),
                                'drop_removed_count': int(drop_removed),
                                'm_needed': int(need),
                                'paired_success': bool(add_success and drop_success),
                                'positive_overlap_after': int(current_overlap),
                                'positive_overlap_before': int(base_overlap),
                                'row_id': row_id,
                                'selected_drop_strategy': record.get('selected_drop_strategy'),
                                'train_m': int(record.get('train_m') or 0),
                            },
                        )

    labels_cpu = bank.labels[positions]
    base_sae_scores = torch.cat(base_sae_chunks, dim=0)
    current_sae_scores = torch.cat(current_sae_chunks, dim=0)
    base_final_scores = torch.cat(base_final_chunks, dim=0)
    current_final_scores = torch.cat(current_final_chunks, dim=0)
    base_final_rank = deps.first_relevant_rank(base_final_scores, labels_cpu)
    current_final_rank = deps.first_relevant_rank(current_final_scores, labels_cpu)
    base_sae_rank = deps.first_relevant_rank(base_sae_scores, labels_cpu)
    current_sae_rank = deps.first_relevant_rank(current_sae_scores, labels_cpu)

    active_summary = {
        'add_active_after': summary_1d(active['add_active_after']),
        'add_active_before': summary_1d(active['add_active_before']),
        'drop_active_after': summary_1d(active['drop_active_after']),
        'drop_active_before': summary_1d(active['drop_active_before']),
        'drop_removed': summary_1d(active['drop_removed']),
        'drop_removed_rows': int(sum(value > 0 for value in active['drop_removed'])),
        'positive_overlap_after': summary_1d(active['positive_overlap_after']),
        'positive_overlap_before': summary_1d(active['positive_overlap_before']),
        'positive_overlap_delta': summary_1d(
            [
                after - before
                for after, before in zip(
                    active['positive_overlap_after'],
                    active['positive_overlap_before'],
                )
            ],
        ),
        'positive_overlap_increased_rows': int(
            sum(
                after > before
                for after, before in zip(
                    active['positive_overlap_after'],
                    active['positive_overlap_before'],
                )
            ),
        ),
    }
    rows = int(labels_cpu.size(0))
    paired_summary = {
        **paired,
        'add_only_success_rate': rate(paired['add_only_success'], rows),
        'drop_only_success_rate': rate(paired['drop_only_success'], rows),
        'neither_success_rate': rate(paired['neither_success'], rows),
        'paired_success_m': int(paired['paired_success']),
        'paired_success_rate': rate(paired['paired_success'], rows),
    }
    gate_summary = {
        'delta_logit_norm': summary_1d(gate_delta['delta_logit_norm']),
        'delta_logit_on_add_atoms': summary_1d(gate_delta['delta_logit_on_add_atoms']),
        'delta_logit_on_drop_atoms': summary_1d(gate_delta['delta_logit_on_drop_atoms']),
        'delta_logit_on_random_atoms': summary_1d(gate_delta['delta_logit_on_random_atoms']),
        'gate': None if not gate_delta['gate'] else summary_1d(gate_delta['gate']),
        'rows_with_gate': int(gate_delta['rows_with_gate']),
    }
    candidate_surface = {
        'base_final_metrics': deps.rank_metrics(base_final_scores, labels_cpu),
        'base_final_positive_rank': summary_1d(base_final_rank.float()),
        'base_sae_metrics': deps.rank_metrics(base_sae_scores, labels_cpu),
        'base_sae_positive_rank': summary_1d(base_sae_rank.float()),
        'current_final_metrics': deps.rank_metrics(current_final_scores, labels_cpu),
        'current_final_positive_rank': summary_1d(current_final_rank.float()),
        'current_sae_metrics': deps.rank_metrics(current_sae_scores, labels_cpu),
        'current_sae_positive_rank': summary_1d(current_sae_rank.float()),
        'final_rank_improved_rows': int((current_final_rank < base_final_rank).sum()),
        'final_rank_worse_rows': int((current_final_rank > base_final_rank).sum()),
        'final_rows_hit20_gained': int(((base_final_rank > 20) & (current_final_rank <= 20)).sum()),
        'final_rows_hit20_lost': int(((base_final_rank <= 20) & (current_final_rank > 20)).sum()),
        'sae_rank_improved_rows': int((current_sae_rank < base_sae_rank).sum()),
        'sae_rank_worse_rows': int((current_sae_rank > base_sae_rank).sum()),
    }
    ratio_summary = {
        'base': robust_ratio_summary(
            row_ids=ratio_rows['row_ids'],
            positive=ratio_rows['base_positive'],
            hard_negative=ratio_rows['base_hard_negative'],
            ratio=ratio_rows['base_ratio'],
            log_ratio=ratio_rows['base_log_ratio'],
            trim_fraction=float(args.trim_fraction),
            max_row_ids=int(args.max_ratio_row_ids),
        ),
        'current': robust_ratio_summary(
            row_ids=ratio_rows['row_ids'],
            positive=ratio_rows['current_positive'],
            hard_negative=ratio_rows['current_hard_negative'],
            ratio=ratio_rows['current_ratio'],
            log_ratio=ratio_rows['current_log_ratio'],
            trim_fraction=float(args.trim_fraction),
            max_row_ids=int(args.max_ratio_row_ids),
        ),
        'delta_current_minus_base': {
            'log_ratio': summary_1d(
                [
                    current - base
                    for current, base in zip(
                        ratio_rows['current_log_ratio'],
                        ratio_rows['base_log_ratio'],
                    )
                ],
            ),
            'ratio': summary_1d(
                [
                    current - base
                    for current, base in zip(
                        ratio_rows['current_ratio'],
                        ratio_rows['base_ratio'],
                    )
                ],
            ),
        },
    }
    config = payload.get('config') or {}
    output: dict[str, Any] = {
        'active_atoms': active_summary,
        'add_rank_gap': finalize_add_rank_summary(
            accumulator=add_accumulator,
            cutoffs=cutoffs,
            rows=rows,
        ),
        'candidate_surface': candidate_surface,
        'checkpoint': str(path),
        'checkpoint_step': checkpoint_step(payload),
        'config': {
            'feature_k': int(feature_k),
            'fusion_bm25_mode': str(fusion['bm25_mode']),
            'fusion_normalize_sae': bool(fusion['normalize_sae']),
            'n_features': int(n_features),
            'query_adapter': str(config.get('query_adapter') or current_args.query_adapter),
            'query_adapter_alpha': float(config.get('query_adapter_alpha') or current_args.query_adapter_alpha),
            'query_adapter_gated': parse_bool(
                config.get('query_adapter_gated', current_args.query_adapter_gated),
            ),
            'query_adapter_rank': int(config.get('query_adapter_rank') or current_args.query_adapter_rank),
        },
        'gate_delta': gate_summary,
        'label': label,
        'paired_success': paired_summary,
        'robust_ratio': ratio_summary,
        'rows': rows,
    }
    if bool(args.include_row_details):
        output['row_diagnostics'] = row_details
        output['row_diagnostics_truncated'] = (
            int(args.max_row_details) > 0
            and len(row_details) < rows
        )
    return output


def main() -> int:
    args = parse_args()
    if int(args.batch_size) <= 0:
        raise ValueError('--batch-size must be positive')
    if int(args.candidate_k) <= 0:
        raise ValueError('--candidate-k must be positive')
    specs = parse_checkpoint_specs(
        args.checkpoint,
        run_dirs=args.run_dir,
        steps=args.step,
    )
    deps = load_runtime_deps()
    global torch
    torch = deps.torch
    device = torch.device(
        args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu',
    )
    log(f'loading eval bank root={args.eval_root}')
    bank = deps.load_candidate_bank(
        args.eval_root,
        name='eval',
        candidate_k=int(args.candidate_k),
        max_rows=int(args.max_eval_rows),
        seed=int(args.seed),
    )
    targets = deps.load_targets(args.target_jsonl)
    positions, records = deps.indexed_records(bank, targets)
    log(f'matched target rows={int(positions.numel())} checkpoints={len(specs)} device={device}')

    diagnostics: list[dict[str, Any]] = []
    checkpoint_map: dict[str, str] = {}
    for label, path in specs:
        log(f'evaluating {label} checkpoint={path}')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        diagnostics.append(
            evaluate_checkpoint(
                deps=deps,
                label=label,
                path=path,
                payload=payload,
                bank=bank,
                positions=positions,
                records=records,
                args=args,
                device=device,
            ),
        )
        checkpoint_map[label] = str(path)

    output = {
        'checkpoints': checkpoint_map,
        'config': {
            key: jsonable_config_value(value)
            for key, value in vars(args).items()
        },
        'device': str(device),
        'diagnostics': diagnostics,
        'eval_root': str(args.eval_root),
        'target_jsonl': str(args.target_jsonl),
    }
    deps.write_json(args.output, output)
    log(json.dumps({'event': 'wrote_q0_diagnostics', 'output': str(args.output)}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
