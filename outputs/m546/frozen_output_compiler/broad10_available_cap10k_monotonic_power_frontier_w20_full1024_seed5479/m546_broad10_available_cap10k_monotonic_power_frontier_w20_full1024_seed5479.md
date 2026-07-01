# M546 Frozen Dense-Root Output Compiler

M546 freezes the dense root and trains only the output compiler.
It uses document text and deterministic dense-derived posting targets.
Queries, qrels, BM25, route positives, and ranking losses are excluded.

## Macro Teacher-Fit Gate

| Source | Support Cos | Support MSE | Active Recall | Soft KL | Selection Prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| `epoch0_raw` | 0.986847 | 0.00002569 | 0.93355 | 0.18689 | 0.98673 |
| `best` | 0.986560 | 0.00002973 | 0.93355 | 0.16272 | 0.98673 |

## Dense Root Diagnostics

| Source | Dense Cos | Dense MSE |
| --- | ---: | ---: |
| `epoch0_raw` | 0.986847 | 0.00002569 |
| `best` | 0.986847 | 0.00002569 |

## Prefix Retention

| Metric | Initial | Best |
| --- | ---: | ---: |
| `top128_recall_teacher_top128` | 0.933553 | 0.933553 |
| `top128_recall_teacher_top512` | 0.249271 | 0.249271 |
| `top160_recall_teacher_top128` | 0.966251 | 0.966251 |
| `top160_recall_teacher_top512` | 0.311276 | 0.311276 |
| `top192_recall_teacher_top128` | 0.976476 | 0.976476 |
| `top192_recall_teacher_top512` | 0.373123 | 0.373123 |
| `top224_recall_teacher_top128` | 0.982640 | 0.982640 |
| `top224_recall_teacher_top512` | 0.434756 | 0.434756 |
| `top256_recall_teacher_top128` | 0.986735 | 0.986735 |
| `top256_recall_teacher_top512` | 0.496137 | 0.496137 |
| `top384_recall_teacher_top128` | 0.994273 | 0.994273 |
| `top384_recall_teacher_top512` | 0.737466 | 0.737466 |
| `top512_recall_teacher_top128` | 0.997044 | 0.997044 |
| `top512_recall_teacher_top512` | 0.956891 | 0.956891 |

## Training

`{'compiler_hidden_dims': 0, 'compiler_mode': 'monotonic_power', 'dense_root': 'frozen', 'delta_scale': 0.1, 'dropout': 0.02, 'output_compiler': 'monotonic_power', 'train_dense_head': False, 'training_stage': 'frozen_dense_root_output_compiler', 'best_active_recall': 0.93355331, 'best_epoch': 1, 'best_checkpoint': 'step 300', 'best_selection_prefix_recall': 0.98673477, 'best_soft_support_kl': 0.16271955, 'best_support_cosine': 0.98656008, 'device': 'cuda', 'eval_every_steps': 100, 'epochs': 1, 'global_steps': 300, 'initial_active_recall': 0.93355331, 'initial_selection_prefix_recall': 0.98673477, 'initial_soft_support_kl': 0.18688779, 'initial_support_cosine': 0.98684744, 'rows': 98674, 'max_train_steps': 300, 'monotonic_gamma': 1.02514839, 'selection_metric': 'kl_first', 'total_parameters': 598147073, 'trace': [{'epoch': 0, 'checkpoint': 'epoch0', 'eval_active_jaccard': 0.89034597, 'eval_active_magnitude_cosine': 0.99592924, 'eval_active_recall': 0.93355331, 'eval_dense_cosine': 0.98684744, 'eval_dense_mse': 2.569e-05, 'eval_sign_accuracy_on_target_active': 0.99967041, 'eval_signed_active_recall': 0.93355331, 'eval_soft_support_kl': 0.18688779, 'eval_support_cosine': 0.98684744, 'eval_support_mse': 2.569e-05, 'eval_top128_recall_teacher_top128': 0.93355331, 'eval_top128_recall_teacher_top512': 0.24927082, 'eval_top160_recall_teacher_top128': 0.96625061, 'eval_top160_recall_teacher_top512': 0.31127625, 'eval_top192_recall_teacher_top128': 0.97647552, 'eval_top192_recall_teacher_top512': 0.3731226, 'eval_top224_recall_teacher_top128': 0.98264008, 'eval_top224_recall_teacher_top512': 0.43475647, 'eval_top256_recall_teacher_top128': 0.98673477, 'eval_top256_recall_teacher_top512': 0.49613705, 'eval_top384_recall_teacher_top128': 0.99427338, 'eval_top384_recall_teacher_top512': 0.73746605, 'eval_top512_recall_teacher_top128': 0.99704437, 'eval_top512_recall_teacher_top512': 0.95689087}, {'active_boundary': 0.0, 'active_magnitude': 4.25e-06, 'active_rank': 0.0, 'dense_cosine': 0.0134427, 'dense_mse': 2.626e-05, 'identity_anchor': 2.8e-07, 'inactive': 7.433e-05, 'loss': 0.45130921, 'sign': 0.26829346, 'soft_support_kl': 0.18158252, 'support_cosine': 0.01348633, 'support_mse': 2.621e-05, 'checkpoint': 'step100', 'epoch': 1, 'global_step': 100, 'step': 100, 'monotonic_gamma': 1.00957274, 'eval_active_jaccard': 0.89034597, 'eval_active_magnitude_cosine': 0.99583041, 'eval_active_recall': 0.93355331, 'eval_dense_cosine': 0.98684744, 'eval_dense_mse': 2.569e-05, 'eval_sign_accuracy_on_target_active': 0.99967041, 'eval_signed_active_recall': 0.93355331, 'eval_soft_support_kl': 0.17674867, 'eval_support_cosine': 0.98675583, 'eval_support_mse': 2.594e-05, 'eval_top128_recall_teacher_top128': 0.93355331, 'eval_top128_recall_teacher_top512': 0.24927082, 'eval_top160_recall_teacher_top128': 0.96625061, 'eval_top160_recall_teacher_top512': 0.31127625, 'eval_top192_recall_teacher_top128': 0.97647552, 'eval_top192_recall_teacher_top512': 0.3731226, 'eval_top224_recall_teacher_top128': 0.98264008, 'eval_top224_recall_teacher_top512': 0.43475647, 'eval_top256_recall_teacher_top128': 0.98673477, 'eval_top256_recall_teacher_top512': 0.49613705, 'eval_top384_recall_teacher_top128': 0.99427338, 'eval_top384_recall_teacher_top512': 0.73746605, 'eval_top512_recall_teacher_top128': 0.99704437, 'eval_top512_recall_teacher_top512': 0.95689087, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}, {'active_boundary': 0.0, 'active_magnitude': 4.51e-06, 'active_rank': 0.0, 'dense_cosine': 0.01366856, 'dense_mse': 2.67e-05, 'identity_anchor': 1.05e-06, 'inactive': 7.184e-05, 'loss': 0.45689208, 'sign': 0.27170913, 'soft_support_kl': 0.18170893, 'support_cosine': 0.01375916, 'support_mse': 2.712e-05, 'checkpoint': 'step200', 'epoch': 1, 'global_step': 200, 'step': 200, 'monotonic_gamma': 1.01798785, 'eval_active_jaccard': 0.89034597, 'eval_active_magnitude_cosine': 0.99573951, 'eval_active_recall': 0.93355331, 'eval_dense_cosine': 0.98684744, 'eval_dense_mse': 2.569e-05, 'eval_sign_accuracy_on_target_active': 0.99967041, 'eval_signed_active_recall': 0.93355331, 'eval_soft_support_kl': 0.16878363, 'eval_support_cosine': 0.98665721, 'eval_support_mse': 2.75e-05, 'eval_top128_recall_teacher_top128': 0.93355331, 'eval_top128_recall_teacher_top512': 0.24927082, 'eval_top160_recall_teacher_top128': 0.96625061, 'eval_top160_recall_teacher_top512': 0.31127625, 'eval_top192_recall_teacher_top128': 0.97647552, 'eval_top192_recall_teacher_top512': 0.3731226, 'eval_top224_recall_teacher_top128': 0.98264008, 'eval_top224_recall_teacher_top512': 0.43475647, 'eval_top256_recall_teacher_top128': 0.98673477, 'eval_top256_recall_teacher_top512': 0.49613705, 'eval_top384_recall_teacher_top128': 0.99427338, 'eval_top384_recall_teacher_top512': 0.73746605, 'eval_top512_recall_teacher_top128': 0.99704437, 'eval_top512_recall_teacher_top512': 0.95689087, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}, {'active_boundary': 0.0, 'active_magnitude': 4.61e-06, 'active_rank': 0.0, 'dense_cosine': 0.01297042, 'dense_mse': 2.533e-05, 'identity_anchor': 2.09e-06, 'inactive': 6.923e-05, 'loss': 0.43326206, 'sign': 0.27466205, 'soft_support_kl': 0.17107025, 'support_cosine': 0.01310959, 'support_mse': 2.663e-05, 'checkpoint': 'step300', 'epoch': 1, 'global_step': 300, 'step': 300, 'monotonic_gamma': 1.02514839, 'eval_active_jaccard': 0.89034597, 'eval_active_magnitude_cosine': 0.99565918, 'eval_active_recall': 0.93355331, 'eval_dense_cosine': 0.98684744, 'eval_dense_mse': 2.569e-05, 'eval_sign_accuracy_on_target_active': 0.99967041, 'eval_signed_active_recall': 0.93355331, 'eval_soft_support_kl': 0.16271955, 'eval_support_cosine': 0.98656008, 'eval_support_mse': 2.973e-05, 'eval_top128_recall_teacher_top128': 0.93355331, 'eval_top128_recall_teacher_top512': 0.24927082, 'eval_top160_recall_teacher_top128': 0.96625061, 'eval_top160_recall_teacher_top512': 0.31127625, 'eval_top192_recall_teacher_top128': 0.97647552, 'eval_top192_recall_teacher_top512': 0.3731226, 'eval_top224_recall_teacher_top128': 0.98264008, 'eval_top224_recall_teacher_top512': 0.43475647, 'eval_top256_recall_teacher_top128': 0.98673477, 'eval_top256_recall_teacher_top512': 0.49613705, 'eval_top384_recall_teacher_top128': 0.99427338, 'eval_top384_recall_teacher_top512': 0.73746605, 'eval_top512_recall_teacher_top128': 0.99704437, 'eval_top512_recall_teacher_top512': 0.95689087, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}], 'trainable_parameters': 1, 'model_checkpoint': '/home/huoju/leask/runs/ii42-m546-frozen-output-compiler-v1/broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5479/m546_broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5479_compiler.pt'}`

## Task Diagnostics

| Task | Train Docs | Eval Docs | Support Cos | Active | KL | Selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 8674 | 1024 | 0.994847 | 0.95376 | 0.07879 | 0.99663 |
| `CQADupstackGamingRetrieval` | 10000 | 1024 | 0.997044 | 0.97138 | 0.06334 | 0.99754 |
| `CQADupstackUnixRetrieval` | 10000 | 1024 | 0.980862 | 0.92119 | 0.26751 | 0.97935 |
| `ClimateFEVERHardNegatives` | 10000 | 1024 | 0.986687 | 0.91769 | 0.16330 | 0.98972 |
| `FEVERHardNegatives` | 10000 | 1024 | 0.993934 | 0.95746 | 0.11563 | 0.99546 |
| `FiQA2018` | 10000 | 1024 | 0.990168 | 0.94519 | 0.13101 | 0.99079 |
| `HotpotQAHardNegatives` | 10000 | 1024 | 0.999228 | 0.98032 | 0.05228 | 0.99998 |
| `SCIDOCS` | 10000 | 1024 | 0.992232 | 0.94137 | 0.09908 | 0.99484 |
| `TRECCOVID` | 10000 | 1024 | 0.988703 | 0.91734 | 0.13865 | 0.99363 |
| `Touche2020Retrieval.v3` | 10000 | 1024 | 0.941896 | 0.82984 | 0.51761 | 0.92941 |

## Config

`{'active_boundary_margin': 0.005, 'active_boundary_negatives': 32, 'active_boundary_temperature': 0.05, 'active_boundary_weight': 0.0, 'active_dims': 128, 'active_floor_selection': True, 'active_floor_tolerance': 0.0, 'active_rank_margin': 0.01, 'active_rank_negative_pool': 'support', 'active_rank_negatives': 128, 'active_rank_temperature': 0.05, 'active_rank_weight': 0.0, 'compiler_hidden_dims': 0, 'compiler_mode': 'monotonic_power', 'delta_scale': 0.1, 'eval_every_steps': 100, 'eval_doc_rows': 1024, 'identity_anchor_weight': 0.0, 'kl_improvement_selection': True, 'kl_improvement_tolerance': 0.0, 'max_train_steps': 300, 'max_doc_rows_per_task': 10000, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': 'main', 'regression_active_recall_drop': 0.02, 'regression_soft_kl_rise': 0.05, 'regression_support_cosine_drop': 0.002, 'selection_prefix': 256, 'selection_mode': 'kl_first', 'shared_root': '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'stop_on_initial_regression': True, 'support_prefix': 512, 'support_floor_selection': True, 'support_floor_tolerance': 0.0005, 'target_mode': 'dense_signed', 'tasks': ['ArguAna', 'CQADupstackGamingRetrieval', 'CQADupstackUnixRetrieval', 'ClimateFEVERHardNegatives', 'FEVERHardNegatives', 'FiQA2018', 'HotpotQAHardNegatives', 'SCIDOCS', 'TRECCOVID', 'Touche2020Retrieval.v3'], 'teacher_surface': 'row_int8', 'train_dense_head': False, 'training_objective': 'frozen_dense_root_output_compiler_teacher_fit'}`
