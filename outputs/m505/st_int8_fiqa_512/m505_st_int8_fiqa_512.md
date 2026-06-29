# M505 Model-Side PPLX Compression Probe

M505 checks whether lower-precision or quantized PPLX model loading can
reproduce the materialized dense teacher before any posting adapter is
trained.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `FiQA2018`
- Modes: `st_int8`
- Pools: `official`
- Sample docs/query: `512` / `64`

## Macro

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99978 | 1.00000 | 0.99973 | 0.99750 | 0.99750 |

## Per Task

### FiQA2018

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99978 | 1.00000 | 0.99973 | 0.99750 | 0.99750 |
