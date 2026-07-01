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

`{'adapter': 'lora', 'lora_alpha': 16.0, 'lora_dropout': 0.05, 'lora_modules': ['layer26.self_attn.q_proj', 'layer26.self_attn.k_proj', 'layer26.self_attn.v_proj', 'layer26.self_attn.o_proj', 'layer26.mlp.gate_proj', 'layer26.mlp.up_proj', 'layer26.mlp.down_proj', 'layer27.self_attn.q_proj', 'layer27.self_attn.k_proj', 'layer27.self_attn.v_proj', 'layer27.self_attn.o_proj', 'layer27.mlp.gate_proj', 'layer27.mlp.up_proj', 'layer27.mlp.down_proj'], 'lora_rank': 8, 'train_last_layers': 2, 'product_shape': 'tied_dense_coordinates', 'best_active_recall': 0.94599915, 'best_cosine': 0.99026477, 'best_epoch': 0, 'device': 'cuda', 'epochs': 2, 'initial_active_recall': 0.94599915, 'initial_cosine': 0.99026477, 'rows': 2048, 'total_parameters': 597458944, 'trace': [{'epoch': 0, 'eval_active_jaccard': 0.90988904, 'eval_active_magnitude_cosine': 0.99700158, 'eval_active_recall': 0.94599915, 'eval_cosine': 0.99026477, 'eval_mse': 1.901e-05, 'eval_sign_accuracy_on_target_active': 0.99981689, 'eval_signed_active_recall': 0.94599915}, {'active_bce': 0.27448919, 'active_magnitude': 2.65e-06, 'cosine': 0.00867669, 'inactive': 0.00047626, 'loss': 0.49462786, 'mse': 1.599e-05, 'relational': 0.00015995, 'sign': 0.26196096, 'epoch': 1, 'eval_active_jaccard': 0.89158985, 'eval_active_magnitude_cosine': 0.99671215, 'eval_active_recall': 0.93652344, 'eval_cosine': 0.9898684, 'eval_mse': 1.979e-05, 'eval_sign_accuracy_on_target_active': 0.99980164, 'eval_signed_active_recall': 0.93652344}, {'active_bce': 0.27252671, 'active_magnitude': 2.81e-06, 'cosine': 0.00882658, 'inactive': 0.00047096, 'loss': 0.49165284, 'mse': 1.629e-05, 'relational': 0.00017312, 'sign': 0.2606312, 'epoch': 2, 'eval_active_jaccard': 0.88242184, 'eval_active_magnitude_cosine': 0.99655628, 'eval_active_recall': 0.93162537, 'eval_cosine': 0.98960805, 'eval_mse': 2.03e-05, 'eval_sign_accuracy_on_target_active': 0.99980164, 'eval_signed_active_recall': 0.93162537}], 'trainable_parameters': 1409024}`

## Task Diagnostics

| Task | Train Docs | Eval Docs | Active | Cosine | Signed Active |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FiQA2018` | 2048 | 512 | 0.94600 | 0.99026 | 0.94600 |

## Config

`{'active_dims': 128, 'adapter': 'lora', 'eval_doc_rows': 512, 'max_doc_rows_per_task': 2048, 'model_name': 'perplexity-ai/pplx-embed-v1-0.6B', 'model_revision': '2c4d510dd4a732063c31a0f70193e35067b51fd8', 'shared_root': '/home/huoju/leask/runs/mteb-eng-v2-retrieval-history-p0-v1/_shared/tasks', 'tasks': ['FiQA2018'], 'teacher_surface': 'row_int8'}`
