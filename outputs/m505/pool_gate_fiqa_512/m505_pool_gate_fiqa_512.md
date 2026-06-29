# M505 Model-Side PPLX Compression Probe

M505 checks whether lower-precision or quantized PPLX model loading can
reproduce the materialized dense teacher before any posting adapter is
trained.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `FiQA2018`
- Modes: `bf16, fp32`
- Pools: `mean, last, cls`
- Sample docs/query: `512` / `64`

## Macro

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bf16_mean` | `ok` | 0.98985 | 0.99916 | 0.99323 | 0.96047 | 0.95937 |
| `bf16_last` | `ok` | 0.77412 | 0.50858 | 0.33494 | 0.52047 | 0.52078 |
| `bf16_cls` | `ok` | 0.67613 | 0.81313 | 0.66735 | 0.56656 | 0.56781 |
| `fp32_mean` | `ok` | 0.98994 | 0.99926 | 0.99329 | 0.96125 | 0.96172 |
| `fp32_last` | `ok` | 0.77514 | 0.50826 | 0.33738 | 0.52188 | 0.52156 |
| `fp32_cls` | `ok` | 0.67586 | 0.81325 | 0.66765 | 0.56766 | 0.56766 |

## Per Task

### FiQA2018

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bf16_mean` | `ok` | 0.98985 | 0.99916 | 0.99323 | 0.96047 | 0.95937 |
| `bf16_last` | `ok` | 0.77412 | 0.50858 | 0.33494 | 0.52047 | 0.52078 |
| `bf16_cls` | `ok` | 0.67613 | 0.81313 | 0.66735 | 0.56656 | 0.56781 |
| `fp32_mean` | `ok` | 0.98994 | 0.99926 | 0.99329 | 0.96125 | 0.96172 |
| `fp32_last` | `ok` | 0.77514 | 0.50826 | 0.33738 | 0.52188 | 0.52156 |
| `fp32_cls` | `ok` | 0.67586 | 0.81325 | 0.66765 | 0.56766 | 0.56766 |
