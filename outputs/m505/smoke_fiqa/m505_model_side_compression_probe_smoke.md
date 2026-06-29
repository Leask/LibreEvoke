# M505 Model-Side PPLX Compression Probe

M505 checks whether lower-precision or quantized PPLX model loading can
reproduce the materialized dense teacher before any posting adapter is
trained.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `FiQA2018`
- Modes: `bf16, fp32, fp16, dynamic_int8_cpu, bnb_int8, bnb_int4`
- Sample docs/query: `64` / `16`

## Macro

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `ok` | 0.98196 | 0.99930 | 0.97997 | 1.00000 | 1.00000 |
| `fp32` | `ok` | 0.98201 | 0.99940 | 0.97992 | 1.00000 | 1.00000 |
| `fp16` | `ok` | nan | nan | nan | 1.00000 | 1.00000 |
| `dynamic_int8_cpu` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int8` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int4` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

## Failed Modes

- `dynamic_int8_cpu`: RuntimeError('unknown architecure')
- `bnb_int8`: RuntimeError('bitsandbytes is not installed')
- `bnb_int4`: RuntimeError('bitsandbytes is not installed')

## Per Task

### FiQA2018

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `ok` | 0.98196 | 0.99930 | 0.97997 | 1.00000 | 1.00000 |
| `fp32` | `ok` | 0.98201 | 0.99940 | 0.97992 | 1.00000 | 1.00000 |
| `fp16` | `ok` | nan | nan | nan | 1.00000 | 1.00000 |
| `dynamic_int8_cpu` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int8` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int4` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
