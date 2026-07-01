# M546 Frozen Dense-Root Output Compiler

M546 freezes the dense root and trains only the output compiler.
It uses document text and deterministic dense-derived posting targets.
Queries, qrels, BM25, route positives, and ranking losses are excluded.

## Macro Teacher-Fit Gate

| Source | Support Cos | Support MSE | Active Recall | Soft KL | Selection Prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| `epoch0_raw` | 0.987086 | 0.00002503 | 0.93394 | 0.18349 | 0.98732 |
| `best` | 0.986789 | 0.00002934 | 0.93394 | 0.15913 | 0.98732 |

## Dense Root Diagnostics

| Source | Dense Cos | Dense MSE |
| --- | ---: | ---: |
| `epoch0_raw` | 0.987086 | 0.00002503 |
| `best` | 0.987086 | 0.00002503 |

## Prefix Retention

| Metric | Initial | Best |
| --- | ---: | ---: |
| `top128_recall_teacher_top128` | 0.933940 | 0.933940 |
| `top128_recall_teacher_top512` | 0.249320 | 0.249320 |
| `top160_recall_teacher_top128` | 0.966925 | 0.966925 |
| `top160_recall_teacher_top512` | 0.311373 | 0.311373 |
| `top192_recall_teacher_top128` | 0.977231 | 0.977231 |
| `top192_recall_teacher_top512` | 0.373259 | 0.373259 |
| `top224_recall_teacher_top128` | 0.983269 | 0.983269 |
| `top224_recall_teacher_top512` | 0.434915 | 0.434915 |
| `top256_recall_teacher_top128` | 0.987323 | 0.987323 |
| `top256_recall_teacher_top512` | 0.496321 | 0.496321 |
| `top384_recall_teacher_top128` | 0.994678 | 0.994678 |
| `top384_recall_teacher_top512` | 0.737770 | 0.737770 |
| `top512_recall_teacher_top128` | 0.997325 | 0.997325 |
| `top512_recall_teacher_top512` | 0.957046 | 0.957046 |

## Training

`{'compiler_hidden_dims': 0, 'compiler_mode': 'monotonic_power', 'dense_root': 'frozen', 'delta_scale': 0.1, 'dropout': 0.02, 'output_compiler': 'monotonic_power', 'train_dense_head': False, 'training_stage': 'frozen_dense_root_output_compiler', 'best_active_recall': 0.93394012, 'best_epoch': 1, 'best_checkpoint': 'step 300', 'best_selection_prefix_recall': 0.987323, 'best_soft_support_kl': 0.15913136, 'best_support_cosine': 0.98678922, 'device': 'cuda', 'eval_every_steps': 100, 'epochs': 1, 'global_steps': 300, 'initial_active_recall': 0.93394012, 'initial_selection_prefix_recall': 0.987323, 'initial_soft_support_kl': 0.18349337, 'initial_support_cosine': 0.98708631, 'rows': 98674, 'max_train_steps': 300, 'monotonic_gamma': 1.02574456, 'selection_metric': 'kl_first', 'total_parameters': 598147073, 'trace': [{'epoch': 0, 'checkpoint': 'epoch0', 'eval_active_jaccard': 0.89057092, 'eval_active_magnitude_cosine': 0.99595071, 'eval_active_recall': 0.93394012, 'eval_dense_cosine': 0.98708631, 'eval_dense_mse': 2.503e-05, 'eval_sign_accuracy_on_target_active': 0.99969482, 'eval_signed_active_recall': 0.93393936, 'eval_soft_support_kl': 0.18349337, 'eval_support_cosine': 0.98708631, 'eval_support_mse': 2.503e-05, 'eval_top128_recall_teacher_top128': 0.93394012, 'eval_top128_recall_teacher_top512': 0.24931984, 'eval_top160_recall_teacher_top128': 0.96692505, 'eval_top160_recall_teacher_top512': 0.31137333, 'eval_top192_recall_teacher_top128': 0.97723083, 'eval_top192_recall_teacher_top512': 0.37325935, 'eval_top224_recall_teacher_top128': 0.98326874, 'eval_top224_recall_teacher_top512': 0.43491459, 'eval_top256_recall_teacher_top128': 0.987323, 'eval_top256_recall_teacher_top512': 0.49632111, 'eval_top384_recall_teacher_top128': 0.9946785, 'eval_top384_recall_teacher_top512': 0.73777046, 'eval_top512_recall_teacher_top128': 0.99732513, 'eval_top512_recall_teacher_top512': 0.95704613}, {'active_boundary': 0.0, 'active_magnitude': 4.9e-06, 'active_rank': 0.0, 'dense_cosine': 0.01557882, 'dense_mse': 3.043e-05, 'identity_anchor': 2.8e-07, 'inactive': 7.616e-05, 'loss': 0.50255568, 'sign': 0.26892987, 'soft_support_kl': 0.19014811, 'support_cosine': 0.01562038, 'support_mse': 3.034e-05, 'checkpoint': 'step100', 'epoch': 1, 'global_step': 100, 'step': 100, 'monotonic_gamma': 1.00943136, 'eval_active_jaccard': 0.89057092, 'eval_active_magnitude_cosine': 0.99585451, 'eval_active_recall': 0.93394012, 'eval_dense_cosine': 0.98708631, 'eval_dense_mse': 2.503e-05, 'eval_sign_accuracy_on_target_active': 0.99969482, 'eval_signed_active_recall': 0.93393936, 'eval_soft_support_kl': 0.17360065, 'eval_support_cosine': 0.98699584, 'eval_support_mse': 2.529e-05, 'eval_top128_recall_teacher_top128': 0.93394012, 'eval_top128_recall_teacher_top512': 0.24931984, 'eval_top160_recall_teacher_top128': 0.96692505, 'eval_top160_recall_teacher_top512': 0.31137333, 'eval_top192_recall_teacher_top128': 0.97723083, 'eval_top192_recall_teacher_top512': 0.37325935, 'eval_top224_recall_teacher_top128': 0.98326874, 'eval_top224_recall_teacher_top512': 0.43491459, 'eval_top256_recall_teacher_top128': 0.987323, 'eval_top256_recall_teacher_top512': 0.49632111, 'eval_top384_recall_teacher_top128': 0.9946785, 'eval_top384_recall_teacher_top512': 0.73777046, 'eval_top512_recall_teacher_top128': 0.99732513, 'eval_top512_recall_teacher_top512': 0.95704613, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}, {'active_boundary': 0.0, 'active_magnitude': 4.82e-06, 'active_rank': 0.0, 'dense_cosine': 0.01476037, 'dense_mse': 2.883e-05, 'identity_anchor': 1.06e-06, 'inactive': 7.285e-05, 'loss': 0.47893061, 'sign': 0.27206662, 'soft_support_kl': 0.18187939, 'support_cosine': 0.01485256, 'support_mse': 2.924e-05, 'checkpoint': 'step200', 'epoch': 1, 'global_step': 200, 'step': 200, 'monotonic_gamma': 1.01841474, 'eval_active_jaccard': 0.89057092, 'eval_active_magnitude_cosine': 0.99575848, 'eval_active_recall': 0.93394012, 'eval_dense_cosine': 0.98708631, 'eval_dense_mse': 2.503e-05, 'eval_sign_accuracy_on_target_active': 0.99969482, 'eval_signed_active_recall': 0.93393936, 'eval_soft_support_kl': 0.16521197, 'eval_support_cosine': 0.98688987, 'eval_support_mse': 2.699e-05, 'eval_top128_recall_teacher_top128': 0.93394012, 'eval_top128_recall_teacher_top512': 0.24931984, 'eval_top160_recall_teacher_top128': 0.96692505, 'eval_top160_recall_teacher_top512': 0.31137333, 'eval_top192_recall_teacher_top128': 0.97723083, 'eval_top192_recall_teacher_top512': 0.37325935, 'eval_top224_recall_teacher_top128': 0.98326874, 'eval_top224_recall_teacher_top512': 0.43491459, 'eval_top256_recall_teacher_top128': 0.987323, 'eval_top256_recall_teacher_top512': 0.49632111, 'eval_top384_recall_teacher_top128': 0.9946785, 'eval_top384_recall_teacher_top512': 0.73777046, 'eval_top512_recall_teacher_top128': 0.99732513, 'eval_top512_recall_teacher_top512': 0.95704613, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}, {'active_boundary': 0.0, 'active_magnitude': 5.25e-06, 'active_rank': 0.0, 'dense_cosine': 0.01483077, 'dense_mse': 2.897e-05, 'identity_anchor': 2.15e-06, 'inactive': 7.049e-05, 'loss': 0.47734764, 'sign': 0.27534692, 'soft_support_kl': 0.17793896, 'support_cosine': 0.01497043, 'support_mse': 3.015e-05, 'checkpoint': 'step300', 'epoch': 1, 'global_step': 300, 'step': 300, 'monotonic_gamma': 1.02574456, 'eval_active_jaccard': 0.89057092, 'eval_active_magnitude_cosine': 0.99567693, 'eval_active_recall': 0.93394012, 'eval_dense_cosine': 0.98708631, 'eval_dense_mse': 2.503e-05, 'eval_sign_accuracy_on_target_active': 0.99969482, 'eval_signed_active_recall': 0.93393936, 'eval_soft_support_kl': 0.15913136, 'eval_support_cosine': 0.98678922, 'eval_support_mse': 2.934e-05, 'eval_top128_recall_teacher_top128': 0.93394012, 'eval_top128_recall_teacher_top512': 0.24931984, 'eval_top160_recall_teacher_top128': 0.96692505, 'eval_top160_recall_teacher_top512': 0.31137333, 'eval_top192_recall_teacher_top128': 0.97723083, 'eval_top192_recall_teacher_top512': 0.37325935, 'eval_top224_recall_teacher_top128': 0.98326874, 'eval_top224_recall_teacher_top512': 0.43491459, 'eval_top256_recall_teacher_top128': 0.987323, 'eval_top256_recall_teacher_top512': 0.49632111, 'eval_top384_recall_teacher_top128': 0.9946785, 'eval_top384_recall_teacher_top512': 0.73777046, 'eval_top512_recall_teacher_top128': 0.99732513, 'eval_top512_recall_teacher_top512': 0.95704613, 'active_floor_ok': True, 'kl_improvement_ok': True, 'selection_constraints_ok': True, 'support_floor_ok': True}], 'trainable_parameters': 1, 'model_checkpoint': '/home/huoju/leask/runs/ii42-m546-frozen-output-compiler-v1/broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5478/m546_broad10_available_cap10k_monotonic_power_frontier_w20_full1024_seed5478_compiler.pt'}`

## Task Diagnostics

| Task | Train Docs | Eval Docs | Support Cos | Active | KL | Selection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ArguAna` | 8674 | 1024 | 0.993324 | 0.94932 | 0.08694 | 0.99502 |
| `CQADupstackGamingRetrieval` | 10000 | 1024 | 0.996952 | 0.97173 | 0.06955 | 0.99775 |
| `CQADupstackUnixRetrieval` | 10000 | 1024 | 0.983995 | 0.92818 | 0.24026 | 0.98417 |
| `ClimateFEVERHardNegatives` | 10000 | 1024 | 0.986771 | 0.91834 | 0.17520 | 0.98952 |
| `FEVERHardNegatives` | 10000 | 1024 | 0.994202 | 0.95586 | 0.10487 | 0.99577 |
| `FiQA2018` | 10000 | 1024 | 0.989236 | 0.94781 | 0.13019 | 0.99081 |
| `HotpotQAHardNegatives` | 10000 | 1024 | 0.999164 | 0.98093 | 0.05639 | 0.99996 |
| `SCIDOCS` | 10000 | 1024 | 0.993741 | 0.94601 | 0.08696 | 0.99644 |
| `TRECCOVID` | 10000 | 1024 | 0.988021 | 0.91315 | 0.13779 | 0.99320 |
| `Touche2020Retrieval.v3` | 10000 | 1024 | 0.942487 | 0.82806 | 0.50317 | 0.93058 |

## Config

`{'active_boundary_margin': 0.005, 'active_boundary_negatives': 32, 'active_boundary_temperature': 0.05, 'active_boundary_weight': 0.0, 'active_dims': 128, 'active_floor_selection': True, 'active_floor_tolerance': 0.0, 'active_rank_margin': 0.01, 'active_rank_negative_pool': 'support', 'active_rank_negatives': 128, 'active_rank_temperature': 0.05, 'active_rank_weight': 0.0, 'compiler_hidden_dims': 0, 'compiler_mode': 'monotonic_power', 'delta_scale': 0.1, 'eval_every_steps': 100, 'eval_doc_rows': 1024, 'identity_anchor_weight': 0.0, 'kl_improvement_selection': True, 'kl_improvement_tolerance': 0.0, 'max_train_steps': 300, 'max_doc_rows_per_task': 10000, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': 'main', 'regression_active_recall_drop': 0.02, 'regression_soft_kl_rise': 0.05, 'regression_support_cosine_drop': 0.002, 'selection_prefix': 256, 'selection_mode': 'kl_first', 'shared_root': '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'stop_on_initial_regression': True, 'support_prefix': 512, 'support_floor_selection': True, 'support_floor_tolerance': 0.0005, 'target_mode': 'dense_signed', 'tasks': ['ArguAna', 'CQADupstackGamingRetrieval', 'CQADupstackUnixRetrieval', 'ClimateFEVERHardNegatives', 'FEVERHardNegatives', 'FiQA2018', 'HotpotQAHardNegatives', 'SCIDOCS', 'TRECCOVID', 'Touche2020Retrieval.v3'], 'teacher_surface': 'row_int8', 'train_dense_head': False, 'training_objective': 'frozen_dense_root_output_compiler_teacher_fit'}`
