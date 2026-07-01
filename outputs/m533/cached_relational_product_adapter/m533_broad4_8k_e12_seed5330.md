# M533 Cached Relational Product Adapter

M533 trains a cached document-only neural adapter with pointwise and
batch relational dense-sim losses. Queries, qrels, BM25, and ranking
losses are not used.

## Macro

| Source | Active Recall | Cosine | Active Jaccard | MSE |
| --- | ---: | ---: | ---: | ---: |
| `raw` | 0.93707 | 0.99124 | 0.89147 | 0.00001712 |
| `adapted` | 0.93707 | 0.99124 | 0.89147 | 0.00001712 |

## Task Diagnostics

| Task | Raw Active | Adapted Active | Raw Cos | Adapted Cos |
| --- | ---: | ---: | ---: | ---: |
| `FiQA2018` | 0.94680 | 0.94680 | 0.99065 | 0.99065 |
| `ArguAna` | 0.94744 | 0.94744 | 0.99368 | 0.99368 |
| `SCIDOCS` | 0.94228 | 0.94228 | 0.99283 | 0.99283 |
| `TRECCOVID` | 0.91177 | 0.91177 | 0.98779 | 0.98779 |

## Training

`{'best_active_recall': 0.93707143, 'best_epoch': 0, 'initial_active_recall': 0.93707143, 'initial_cosine': 0.99123707, 'trace': [{'active_bce': 0.2764707, 'active_magnitude': 2.51e-06, 'cosine': 0.00859656, 'inactive': 0.00048081, 'loss': 0.07578739, 'mse': 1.658e-05, 'raw_anchor': 0.00038205, 'relational': 0.00010561, 'sign': 0.26277529, 'epoch': 1, 'eval_active_recall': 0.93585417, 'eval_cosine': 0.99149138}, {'active_bce': 0.27631915, 'active_magnitude': 2.48e-06, 'cosine': 0.00823414, 'inactive': 0.00048077, 'loss': 0.07444336, 'mse': 1.59e-05, 'raw_anchor': 0.00053082, 'relational': 9.566e-05, 'sign': 0.26262856, 'epoch': 2, 'eval_active_recall': 0.93518569, 'eval_cosine': 0.99153633}, {'active_bce': 0.27614364, 'active_magnitude': 2.38e-06, 'cosine': 0.00785055, 'inactive': 0.00048052, 'loss': 0.07304524, 'mse': 1.515e-05, 'raw_anchor': 0.00071208, 'relational': 8.643e-05, 'sign': 0.2624635, 'epoch': 3, 'eval_active_recall': 0.93378955, 'eval_cosine': 0.99149089}, {'active_bce': 0.27592494, 'active_magnitude': 2.21e-06, 'cosine': 0.00732025, 'inactive': 0.00048014, 'loss': 0.07114959, 'mse': 1.412e-05, 'raw_anchor': 0.00099301, 'relational': 7.587e-05, 'sign': 0.26223689, 'epoch': 4, 'eval_active_recall': 0.93264849, 'eval_cosine': 0.99138774}, {'active_bce': 0.27562861, 'active_magnitude': 2.03e-06, 'cosine': 0.00668211, 'inactive': 0.00047962, 'loss': 0.06890522, 'mse': 1.287e-05, 'raw_anchor': 0.00137258, 'relational': 6.243e-05, 'sign': 0.26196637, 'epoch': 5, 'eval_active_recall': 0.93101445, 'eval_cosine': 0.99123007}, {'active_bce': 0.27530413, 'active_magnitude': 1.83e-06, 'cosine': 0.00598531, 'inactive': 0.00047906, 'loss': 0.06647788, 'mse': 1.151e-05, 'raw_anchor': 0.00180424, 'relational': 5.078e-05, 'sign': 0.26167364, 'epoch': 6, 'eval_active_recall': 0.92987228, 'eval_cosine': 0.99109632}, {'active_bce': 0.27502575, 'active_magnitude': 1.63e-06, 'cosine': 0.00531421, 'inactive': 0.00047852, 'loss': 0.06420545, 'mse': 1.02e-05, 'raw_anchor': 0.00227645, 'relational': 4.219e-05, 'sign': 0.26139582, 'epoch': 7, 'eval_active_recall': 0.92769947, 'eval_cosine': 0.99085636}, {'active_bce': 0.27475364, 'active_magnitude': 1.47e-06, 'cosine': 0.00471418, 'inactive': 0.00047803, 'loss': 0.06219297, 'mse': 9.03e-06, 'raw_anchor': 0.00271877, 'relational': 3.518e-05, 'sign': 0.26115161, 'epoch': 8, 'eval_active_recall': 0.92737641, 'eval_cosine': 0.99076483}, {'active_bce': 0.27451475, 'active_magnitude': 1.35e-06, 'cosine': 0.00420266, 'inactive': 0.0004776, 'loss': 0.06050708, 'mse': 8.03e-06, 'raw_anchor': 0.00312494, 'relational': 2.981e-05, 'sign': 0.26094516, 'epoch': 9, 'eval_active_recall': 0.9267642, 'eval_cosine': 0.99064811}, {'active_bce': 0.27433883, 'active_magnitude': 1.23e-06, 'cosine': 0.00379213, 'inactive': 0.00047726, 'loss': 0.05915115, 'mse': 7.23e-06, 'raw_anchor': 0.00344523, 'relational': 2.629e-05, 'sign': 0.26077315, 'epoch': 10, 'eval_active_recall': 0.9266836, 'eval_cosine': 0.99057461}, {'active_bce': 0.27419613, 'active_magnitude': 1.14e-06, 'cosine': 0.00345522, 'inactive': 0.000477, 'loss': 0.05804937, 'mse': 6.57e-06, 'raw_anchor': 0.00371824, 'relational': 2.353e-05, 'sign': 0.26063932, 'epoch': 11, 'eval_active_recall': 0.92611592, 'eval_cosine': 0.99045189}, {'active_bce': 0.27406258, 'active_magnitude': 1.09e-06, 'cosine': 0.00319117, 'inactive': 0.00047677, 'loss': 0.05717712, 'mse': 6.05e-06, 'raw_anchor': 0.00392539, 'relational': 2.16e-05, 'sign': 0.26052944, 'epoch': 12, 'eval_active_recall': 0.92648952, 'eval_cosine': 0.99045931}], 'train_rows': 32768, 'trainable_parameters': 25184257}`

## Config

`{'active_dims': 128, 'batch_size': 512, 'cache_manifest': '/home/huoju/leask/runs/ii42-m531-corpus-denseout-cache-v1/broad4_8k/m531_broad4_8k_cache_seed5310.json', 'epochs': 12, 'hidden_dims': 4096, 'relational_weight': 2.0}`
