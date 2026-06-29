# M505 Model-Side PPLX Compression Probe

M505 checks whether lower-precision or quantized PPLX model loading can
reproduce the materialized dense teacher before any posting adapter is
trained.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `FiQA2018`
- Modes: `bf16, fp32, fp16, dynamic_int8_cpu, bnb_int8, bnb_int4`
- Sample docs/query: `512` / `64`

## Macro

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `ok` | 0.98985 | 0.99916 | 0.99323 | 0.96047 | 0.95937 |
| `fp32` | `ok` | 0.98994 | 0.99926 | 0.99329 | 0.96125 | 0.96172 |
| `fp16` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `dynamic_int8_cpu` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int8` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int4` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

## Failed Modes

- `fp16`: non-finite encoded vectors
- `dynamic_int8_cpu`: RuntimeError('unknown architecure')
- `bnb_int8`: RuntimeError('bitsandbytes is not installed')
- `bnb_int4`: RuntimeError('bitsandbytes is not installed')

## Per Task

### FiQA2018

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `bf16` | `ok` | 0.98985 | 0.99916 | 0.99323 | 0.96047 | 0.95937 |
| `fp32` | `ok` | 0.98994 | 0.99926 | 0.99329 | 0.96125 | 0.96172 |
| `fp16` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `dynamic_int8_cpu` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int8` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| `bnb_int4` | `failed` | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
