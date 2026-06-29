# M516 Teacher-Adaptive Route LoRA

M516 trains a tiny qrels-free fanout controller from dense-teacher
candidate coverage on train queries, then evaluates heldout qrels.

## Config

- Tasks: `FiQA2018`
- Fixed prefixes: `['64', '96', '128']`
- Policy prefixes: `[64, 96, 128]`
- Policy train queries/task: `64`

## Macro

| Source | NDCG@10 | R@100 | MRR@20 | MAP@100 | Cand R@100 | Touch | Prefix Hist |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `m516_lora_fixed_p128` | 0.46996 | 0.77407 | 0.57366 | 0.41626 | 0.83781 | 0.50703 | `{}` |
| `m516_lora_policy_rank0` | 0.46391 | 0.77147 | 0.57421 | 0.40893 | 0.81781 | 0.48380 | `{'64': 8, '128': 56}` |
| `m516_lora_policy_rank1` | 0.46391 | 0.77147 | 0.57421 | 0.40893 | 0.81781 | 0.48380 | `{'64': 8, '128': 56}` |
| `m516_lora_policy_rank2` | 0.46391 | 0.77147 | 0.57421 | 0.40893 | 0.81781 | 0.48380 | `{'64': 8, '128': 56}` |
| `m516_lora_fixed_p96` | 0.43941 | 0.73873 | 0.54017 | 0.38607 | 0.78125 | 0.44302 | `{}` |
| `m516_lora_fixed_p64` | 0.40675 | 0.73248 | 0.50925 | 0.35270 | 0.68594 | 0.35784 | `{}` |

## Learned Policies

- `m516_lora_policy_rank0`: `{'feature_weights': (1.0, 0.0, 0.0), 'high_threshold': 0.423147, 'mid_threshold': 0.423147, 'name': 'policy_rank0', 'target_recall': 0.88, 'touch_lambda': 0.02, 'train_candidate_recall': 0.81797, 'train_objective': 0.80385184, 'train_prefix_histogram': {'64': 10, '128': 54}, 'train_touched_ratio': 0.48752}`
- `m516_lora_policy_rank1`: `{'feature_weights': (0.8, 0.2, 0.0), 'high_threshold': 0.536061, 'mid_threshold': 0.536061, 'name': 'policy_rank1', 'target_recall': 0.88, 'touch_lambda': 0.02, 'train_candidate_recall': 0.81797, 'train_objective': 0.80385184, 'train_prefix_histogram': {'64': 10, '128': 54}, 'train_touched_ratio': 0.48752}`
- `m516_lora_policy_rank2`: `{'feature_weights': (0.7, 0.2, 0.1), 'high_threshold': 0.59139, 'mid_threshold': 0.59139, 'name': 'policy_rank2', 'target_recall': 0.88, 'touch_lambda': 0.02, 'train_candidate_recall': 0.81797, 'train_objective': 0.80385184, 'train_prefix_histogram': {'64': 10, '128': 54}, 'train_touched_ratio': 0.48752}`

## Route Training

`{'groups': 32, 'load_balance_weight': 0.0, 'negative_k': 24, 'negative_overlap_weight': 0.0, 'positive_k': 8, 'positive_overlap_weight': 0.0, 'route_train_epochs': 1, 'soft_temperature': 0.05, 'temperature': 0.08, 'anchor_trace': [1.41511936], 'bce_trace': [2.30639815], 'listwise_trace': [0.24486446], 'load_balance_trace': [313.32152128], 'loss_trace': [1.89434977], 'negative_trace': [0.7125319], 'negative_overlap_trace': [0.24289822], 'positive_overlap_trace': [1.64007464]}`

## Base Training

`{'device': 'cuda', 'epochs': 4, 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_layers': 2, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'rows': 768, 'total_parameters': 601661440, 'trainable_parameters': 5611520, 'variant': 'pplx_lora_direct_posting', 'active_bce_trace': [6.7788105, 3.09679985, 2.58313489, 2.30879951], 'active_magnitude_trace': [0.01615529, 0.00467427, 0.0032409, 0.00269092], 'dense_cosine_trace': [0.01943006, 0.00896948, 0.0065806, 0.00527003], 'dense_mse_trace': [3.795e-05, 1.752e-05, 1.285e-05, 1.029e-05], 'inactive_trace': [0.0882807, 0.01503376, 0.00992578, 0.00773174], 'loss_trace': [2.56029963, 1.25783396, 1.05672896, 0.94194841], 'support_cosine_trace': [0.77592731, 0.59375256, 0.5200429, 0.46408644], 'support_loss_trace': [2.54083133, 1.24884689, 1.05013549, 0.9366681], 'support_mse_trace': [0.10350182, 0.01890705, 0.01240867, 0.00971482]}`
