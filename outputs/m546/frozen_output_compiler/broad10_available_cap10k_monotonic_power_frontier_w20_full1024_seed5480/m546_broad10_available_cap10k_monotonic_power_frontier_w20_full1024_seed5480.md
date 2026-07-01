# M546 Frozen Dense-Root Output Compiler

M546 freezes the dense root and trains only the output compiler.
It uses document text and deterministic dense-derived posting targets.
Queries, qrels, BM25, route positives, and ranking losses are excluded.

## Macro Teacher-Fit Gate

| Source | Support Cos | Support MSE | Active Recall | Soft KL | Selection Prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| `epoch0_raw` | 0.987090 | 0.00002521 | 0.93313 | 0.18309 | 0.98729 |
| `best` | 0.986790 | 0.00002960 | 0.93313 | 0.15838 | 0.98729 |

## Dense Root Diagnostics

| Source | Dense Cos | Dense MSE |
| --- | ---: | ---: |
| `epoch0_raw` | 0.987090 | 0.00002521 |
| `best` | 0.987090 | 0.00002521 |

## Prefix Retention

| Metric | Initial | Best |
| --- | ---: | ---: |
| `top128_recall_teacher_top128` | 0.933127 | 0.933127 |
| `top128_recall_teacher_top512` | 0.249335 | 0.249335 |
| `top160_recall_teacher_top128` | 0.966291 | 0.966291 |
| `top160_recall_teacher_top512` | 0.311372 | 0.311372 |
| `top192_recall_teacher_top128` | 0.976892 | 0.976892 |
| `top192_recall_teacher_top512` | 0.373246 | 0.373246 |
| `top224_recall_teacher_top128` | 0.983188 | 0.983188 |
| `top224_recall_teacher_top512` | 0.434903 | 0.434903 |
| `top256_recall_teacher_top128` | 0.987295 | 0.987295 |
| `top256_recall_teacher_top512` | 0.496313 | 0.496313 |
| `top384_recall_teacher_top128` | 0.994666 | 0.994666 |
| `top384_recall_teacher_top512` | 0.737610 | 0.737610 |
| `top512_recall_teacher_top128` | 0.997292 | 0.997292 |
| `top512_recall_teacher_top512` | 0.956616 | 0.956616 |

## Training

`{'compiler_hidden_dims': 0, 'compiler_mode': 'monotonic_power', 'dense_root': 'frozen', 'delta_scale': 0.1, 'dropout': 0.02, 'output_compiler': 'monotonic_power', 'train_dense_head': False, 'training_stage': 'frozen_dense_root_output_compiler', 'best_active_recall': 0.93312683, 'best_epoch': 1, 'best_checkpoint': 'step 300', 'best_selection_prefix_recall': 0.98729477, 'best_soft_support_kl': 0.15838252, 'best_support_cosine': 0.98678996, 'device': 'cuda', 'eval_every_steps': 100, 'epochs': 1, 'global_steps': 300, 'initial_active_recall': 0.93312683, 'initial_selection_prefix_recall': 0.98729477, 'initial_soft_support_kl': 0.18308587, 'initial_support_cosine': 0.9870904, 'rows': 98674, 'max_train_steps': 300, 'monotonic_gamma': 1.02598286, 'selection_metric': 'kl_first', 'total_parameters': 598147073, 'trace': [{'epoch': 0, 'checkpoint': 'epoch0', 'eval_active_jaccard': 0.88929461, 'eval_active_magnitude_cosine': 0.99602318, 'eval_active_recall': 0.93312683, 'eval_dense_cosine': 0.9870904, 'eval_dense_mse': 2.521e-05, 'eval_sign_accuracy_on_target_active': 0.99969254, 'eval_signed_active_recall': 0.93312454, 'eval_soft_support_kl': 0.18308587, 'eval_support_cosine': 0.9870904, 'eval_support_mse': 2.521e-05, 'eval_top128_recall_teacher_top128': 0.93312683, 'eval_top128_recall_teacher_top512': 0.24933491, 'eval_top160_recall_teacher_top128': 0.96629105, 'eval_top160_recall_teacher_top512': 0.31137199, 'eval_top192_recall_teacher_top128': 0.97689209, 'eval_top192_recall_teacher_top512': 0.37324619, 'eval_top224_recall_teacher_top128': 0.98318787, 'eval_top224_recall_teacher_top512': 0.43490276, 'eval_top256_recall_teacher_top128': 0.98729477, 'eval_top256_recall_teacher_top512': 0.49631348, 'eval_top384_recall_teacher_top128': 0.99466553, 'eval_top384_recall_teacher_top512': 0.73760986, 'eval_top512_recall_teacher_top128': 0.99729156, 'eval_top512_recall_teacher_top512': 0.95661602}, {'active_boundary': 0.0, 'active_magnitude': 4.6e-06, 'active_rank': 0.0, 'dense_cosine': 0.01439428, 'dense_mse': 2.811e-05, 'identity_anchor': 2.9e-07, 'inactive': 7.517e-05, 'loss': 0.48561436, 'sign': 0.26867416, 'soft_support_kl': 0.19682929, 'support_cosine': 0.01443925, 'support_mse': 2.807e-05, 'checkpoint': 'step100', 'epoch': 1, 'global_step': 100, 'step': 100, 'monotonic_gamma': 1.00964034, 'eval_active_jaccard': 0.88929461, 'eval_active_magnitude_cosine': 0.99592481, 'eval_active_recall': 0.93312683, 'eval_dense_cosine': 0.9870904, 'eval_dense_mse': 2.521e-05, 'eval_sign_accuracy_on_target_active': 0.99969254, 'eval_signed_active_recall': 0.93312454, 'eval_soft_support_kl': 0.1729246, 'eval_support_cosine': 0.98699769, 'eval_support_mse': 2.549e-05, 'eval_top128_recall_teacher_top128': 0.93312683, 'eval_top128_recall_teacher_top512': 0.24933491, 'eval_top160_recall_teacher_top128': 0.96629105, 'eval_top160_recall_teacher_top512': 0.31137199, 'eval_top192_recall_teacher_top128': 0.97689209, 'eval_top192_recall_teacher_top512': 0.37324619, 'eval_top224_recall_teacher_top128': 0.98318787, 'eval_top224_recall_teacher_top512': 0.43490276, 'eval_top256_recall_teacher_top128': 0.98729477, 'eval_top256_recall_teacher_top512': 0.49631348, 'eval_top384_recall_teacher_top128': 0.99466553, 'eval_top384_recall_teacher_top512': 0.73760986, 'eval_top512_recall_teacher_top128': 0.99729156, 'eval_top512_recall_teacher_top512': 0.95661602, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}, {'active_boundary': 0.0, 'active_magnitude': 4.76e-06, 'active_rank': 0.0, 'dense_cosine': 0.01423168, 'dense_mse': 2.78e-05, 'identity_anchor': 1.08e-06, 'inactive': 7.223e-05, 'loss': 0.47320501, 'sign': 0.2721419, 'soft_support_kl': 0.18665543, 'support_cosine': 0.01432748, 'support_mse': 2.825e-05, 'checkpoint': 'step200', 'epoch': 1, 'global_step': 200, 'step': 200, 'monotonic_gamma': 1.0184325, 'eval_active_jaccard': 0.88929461, 'eval_active_magnitude_cosine': 0.99583079, 'eval_active_recall': 0.93312683, 'eval_dense_cosine': 0.9870904, 'eval_dense_mse': 2.521e-05, 'eval_sign_accuracy_on_target_active': 0.99969254, 'eval_signed_active_recall': 0.93312454, 'eval_soft_support_kl': 0.16467492, 'eval_support_cosine': 0.9868938, 'eval_support_mse': 2.717e-05, 'eval_top128_recall_teacher_top128': 0.93312683, 'eval_top128_recall_teacher_top512': 0.24933491, 'eval_top160_recall_teacher_top128': 0.96629105, 'eval_top160_recall_teacher_top512': 0.31137199, 'eval_top192_recall_teacher_top128': 0.97689209, 'eval_top192_recall_teacher_top512': 0.37324619, 'eval_top224_recall_teacher_top128': 0.98318787, 'eval_top224_recall_teacher_top512': 0.43490276, 'eval_top256_recall_teacher_top128': 0.98729477, 'eval_top256_recall_teacher_top512': 0.49631348, 'eval_top384_recall_teacher_top128': 0.99466553, 'eval_top384_recall_teacher_top512': 0.73760986, 'eval_top512_recall_teacher_top128': 0.99729156, 'eval_top512_recall_teacher_top512': 0.95661602, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}, {'active_boundary': 0.0, 'active_magnitude': 5.32e-06, 'active_rank': 0.0, 'dense_cosine': 0.01493527, 'dense_mse': 2.917e-05, 'identity_anchor': 2.21e-06, 'inactive': 7.038e-05, 'loss': 0.48877769, 'sign': 0.2756401, 'soft_support_kl': 0.18720946, 'support_cosine': 0.01507841, 'support_mse': 3.036e-05, 'checkpoint': 'step300', 'epoch': 1, 'global_step': 300, 'step': 300, 'monotonic_gamma': 1.02598286, 'eval_active_jaccard': 0.88929461, 'eval_active_magnitude_cosine': 0.99574677, 'eval_active_recall': 0.93312683, 'eval_dense_cosine': 0.9870904, 'eval_dense_mse': 2.521e-05, 'eval_sign_accuracy_on_target_active': 0.99969254, 'eval_signed_active_recall': 0.93312454, 'eval_soft_support_kl': 0.15838252, 'eval_support_cosine': 0.98678996, 'eval_support_mse': 2.96e-05, 'eval_top128_recall_teacher_top128': 0.93312683, 'eval_top128_recall_teacher_top512': 0.24933491, 'eval_top160_recall_teacher_top128': 0.96629105, 'eval_top160_recall_teacher_top512': 0.31137199, 'eval_top192_recall_teacher_top128': 0.97689209, 'eval_top192_recall_teacher_top512': 0.37324619, 'eval_top224_recall_teacher_top128': 0.98318787, 'eval_top224_recall_teacher_top512': 0.43490276, 'eval_top256_recall_teacher_top128': 0.98729477, 'eval_top256_recall_teacher_top512': 0.49631348, 'eval_top384_recall_teacher_top128': 0.99466553, 'eval_top384_recall_teacher_top512': 0.73760986, 'eval_top512_recall_teacher_top128': 0.99729156, 'eval_top512_recall_teacher_top512': 0.95661602, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}], 'trainable_parameters': 1, 'model_checkpoint': '/home/huoju/leask/runs/ii42-m546-frozen-output-compiler-v1/broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5480/m546_broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5480_compiler.pt'}`

## Task Diagnostics

| Task | Train Docs | Eval Docs | Support Cos | Active | KL | Selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 8674 | 1024 | 0.992741 | 0.94575 | 0.09220 | 0.99445 |
| `CQADupstackGamingRetrieval` | 10000 | 1024 | 0.996907 | 0.97181 | 0.06766 | 0.99762 |
| `CQADupstackUnixRetrieval` | 10000 | 1024 | 0.982890 | 0.92699 | 0.25366 | 0.98193 |
| `ClimateFEVERHardNegatives` | 10000 | 1024 | 0.987447 | 0.92120 | 0.15405 | 0.99007 |
| `FEVERHardNegatives` | 10000 | 1024 | 0.993310 | 0.95074 | 0.11667 | 0.99538 |
| `FiQA2018` | 10000 | 1024 | 0.990534 | 0.94736 | 0.12150 | 0.99134 |
| `HotpotQAHardNegatives` | 10000 | 1024 | 0.999045 | 0.97978 | 0.05031 | 0.99989 |
| `SCIDOCS` | 10000 | 1024 | 0.992121 | 0.94229 | 0.09144 | 0.99480 |
| `TRECCOVID` | 10000 | 1024 | 0.988041 | 0.91408 | 0.14405 | 0.99329 |
| `Touche2020Retrieval.v3` | 10000 | 1024 | 0.944864 | 0.83126 | 0.49230 | 0.93417 |

## Config

`{'active_boundary_margin': 0.005, 'active_boundary_negatives': 32, 'active_boundary_temperature': 0.05, 'active_boundary_weight': 0.0, 'active_dims': 128, 'active_floor_selection': True, 'active_floor_tolerance': 0.0, 'active_rank_margin': 0.01, 'active_rank_negative_pool': 'support', 'active_rank_negatives': 128, 'active_rank_temperature': 0.05, 'active_rank_weight': 0.0, 'compiler_hidden_dims': 0, 'compiler_mode': 'monotonic_power', 'delta_scale': 0.1, 'eval_every_steps': 100, 'eval_doc_rows': 1024, 'identity_anchor_weight': 0.0, 'kl_improvement_selection': True, 'kl_improvement_tolerance': 0.0, 'max_train_steps': 300, 'max_doc_rows_per_task': 10000, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': 'main', 'regression_active_recall_drop': 0.02, 'regression_soft_kl_rise': 0.05, 'regression_support_cosine_drop': 0.002, 'selection_prefix': 256, 'selection_mode': 'kl_first', 'shared_root': '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'stop_on_initial_regression': True, 'support_prefix': 512, 'support_floor_selection': True, 'support_floor_tolerance': 0.0005, 'target_mode': 'dense_signed', 'tasks': ['ArguAna', 'CQADupstackGamingRetrieval', 'CQADupstackUnixRetrieval', 'ClimateFEVERHardNegatives', 'FEVERHardNegatives', 'FiQA2018', 'HotpotQAHardNegatives', 'SCIDOCS', 'TRECCOVID', 'Touche2020Retrieval.v3'], 'teacher_surface': 'row_int8', 'train_dense_head': False, 'training_objective': 'frozen_dense_root_output_compiler_teacher_fit'}`
