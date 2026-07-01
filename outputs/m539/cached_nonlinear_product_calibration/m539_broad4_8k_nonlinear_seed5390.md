# M539 Cached Nonlinear Product Calibration

M539 trains a residual MLP over cached raw PPLX denseout. It does not
train the text encoder and uses no queries, qrels, BM25 features,
route positives, or ranking losses.

## Macro

| Method | Selection | Top128 | Top512 | Cosine |
| --- | ---: | ---: | ---: | ---: |
| `raw` | 0.993518 | 0.937071 | 0.999307 | 0.991237 |
| `calibrated` | 0.993549 | 0.911980 | 0.999326 | 0.989773 |

## Initial Macro

`{'calibrated': {'cosine': 0.9909672439098358, 'top128_recall_teacher_top128': 0.9311914206540436, 'top160_recall_teacher_top128': 0.9730758192133606, 'top192_recall_teacher_top128': 0.9843708806018117, 'top224_recall_teacher_top128': 0.9901041450342202, 'top256_recall_teacher_top128': 0.993455696897388, 'top384_recall_teacher_top128': 0.9982133683327323, 'top512_recall_teacher_top128': 0.9993052779391594}, 'raw': {'cosine': 0.991237074136734, 'top128_recall_teacher_top128': 0.9370714322165334, 'top160_recall_teacher_top128': 0.9732958647225407, 'top192_recall_teacher_top128': 0.9845048579932248, 'top224_recall_teacher_top128': 0.9901761415093766, 'top256_recall_teacher_top128': 0.9935179192000899, 'top384_recall_teacher_top128': 0.9981771326658637, 'top512_recall_teacher_top128': 0.9993074227170826}}`

## Training

`{'device': 'mps', 'trace': [{'cosine': 0.00929087, 'inactive': 7.497e-05, 'loss': 0.12468725, 'mse': 1.797e-05, 'soft_support_kl': 0.11538191, 'support_magnitude': 9.38e-06, 'epoch': 1}, {'cosine': 0.00965426, 'inactive': 7.572e-05, 'loss': 0.10592844, 'mse': 1.868e-05, 'soft_support_kl': 0.09625927, 'support_magnitude': 9.67e-06, 'epoch': 2}, {'cosine': 0.00988631, 'inactive': 7.601e-05, 'loss': 0.09535953, 'mse': 1.913e-05, 'soft_support_kl': 0.08545799, 'support_magnitude': 9.88e-06, 'epoch': 3}, {'cosine': 0.01001929, 'inactive': 7.615e-05, 'loss': 0.08947287, 'mse': 1.939e-05, 'soft_support_kl': 0.07943817, 'support_magnitude': 1e-05, 'epoch': 4}, {'cosine': 0.0101189, 'inactive': 7.626e-05, 'loss': 0.08576574, 'mse': 1.958e-05, 'soft_support_kl': 0.07563132, 'support_magnitude': 1.007e-05, 'epoch': 5}, {'cosine': 0.01017429, 'inactive': 7.631e-05, 'loss': 0.08277657, 'mse': 1.969e-05, 'soft_support_kl': 0.07258669, 'support_magnitude': 1.012e-05, 'epoch': 6}]}`
