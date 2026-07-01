# M534 Tied Dense Product Distillation

M534 is the corrected first-stage text-to-product route. It trains
document text to the dense-derived teacher surface and derives
posting coordinates directly from that dense output. It uses no
queries, qrels, BM25 features, route positives, or ranking loss.

## Macro

| Source | Active Recall | Cosine | Active Jaccard | Signed Active |
| --- | ---: | ---: | ---: | ---: |
| `epoch0_raw` | 0.94600 | 0.99026 | 0.90989 | 0.94600 |
| `best` | 0.94600 | 0.99026 | 0.90989 | 0.94600 |

## Training

`{'adapter': 'lora', 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'train_last_layers': 2, 'product_shape': 'tied_dense_coordinates', 'best_active_recall': 0.94599915, 'best_cosine': 0.99026477, 'best_epoch': 0, 'device': 'cuda', 'epochs': 2, 'initial_active_recall': 0.94599915, 'initial_cosine': 0.99026477, 'rows': 2048, 'total_parameters': 597458944, 'trace': [{'epoch': 0, 'eval_active_jaccard': 0.90988904, 'eval_active_magnitude_cosine': 0.99700158, 'eval_active_recall': 0.94599915, 'eval_cosine': 0.99026477, 'eval_mse': 1.901e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.94599915}, {'active_bce': 0.27487286, 'active_magnitude': 2.54e-06, 'active_rank': 0.00268495, 'cosine': 0.00856499, 'inactive': 0.0004776, 'loss': 0.43710311, 'mse': 1.577e-05, 'relational': 0.00015624, 'sign': 0.26213541, 'epoch': 1, 'eval_active_jaccard': 0.90148789, 'eval_active_magnitude_cosine': 0.99687686, 'eval_active_recall': 0.94163513, 'eval_cosine': 0.99002349, 'eval_mse': 1.949e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.94163513}, {'active_bce': 0.27398816, 'active_magnitude': 2.62e-06, 'active_rank': 0.00246318, 'cosine': 0.00871436, 'inactive': 0.00047515, 'loss': 0.4337846, 'mse': 1.607e-05, 'relational': 0.00016385, 'sign': 0.26155365, 'epoch': 2, 'eval_active_jaccard': 0.8974179, 'eval_active_magnitude_cosine': 0.99680451, 'eval_active_recall': 0.93954468, 'eval_cosine': 0.98990029, 'eval_mse': 1.973e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.93954468}], 'trainable_parameters': 1409024}`

## Task Diagnostics

| Task | Train Docs | Eval Docs | Active | Cosine | Signed Active |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 2048 | 512 | 0.94600 | 0.99026 | 0.94600 |

## Config

`{'active_dims': 128, 'adapter': 'lora', 'eval_doc_rows': 512, 'max_doc_rows_per_task': 2048, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'shared_root': '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'tasks': ['FiQA2018'], 'teacher_surface': 'row_int8'}`
