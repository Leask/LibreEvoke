# M505 Model-Side PPLX Compression Probe

M505 checks whether lower-precision or quantized PPLX model loading can
reproduce the materialized dense teacher before any posting adapter is
trained.

## Config

- Model: `perplexity-ai/pplx-embed-v1-0.6B`
- Tasks: `ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval, ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives, SCIDOCS, TRECCOVID, Touche2020Retrieval.v3`
- Modes: `st_int8`
- Pools: `official`
- Sample docs/query: `512` / `64`

## Macro

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99941 | 0.99999 | 0.99963 | 0.99596 | 0.99587 |

## Per Task

### ArguAna

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 1.00000 | 0.99992 | 0.99997 | 0.99906 | 0.99922 |

### CQADupstackGamingRetrieval

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 1.00000 | 1.00000 | 0.99999 | 0.99953 | 0.99953 |

### CQADupstackUnixRetrieval

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99953 | 1.00000 | 0.99972 | 0.99484 | 0.99484 |

### ClimateFEVERHardNegatives

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99980 | 1.00000 | 0.99990 | 0.99813 | 0.99750 |

### FEVERHardNegatives

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99999 | 1.00000 | 0.99999 | 0.99953 | 0.99938 |

### FiQA2018

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99978 | 1.00000 | 0.99973 | 0.99750 | 0.99750 |

### HotpotQAHardNegatives

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 1.00000 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |

### SCIDOCS

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99993 | 1.00000 | 0.99995 | 0.99859 | 0.99844 |

### TRECCOVID

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99999 | 1.00000 | 1.00000 | 0.99980 | 0.99940 |

### Touche2020Retrieval.v3

| Mode | Status | Doc Cos | Query Cos | Score Pearson | Top100 | RowInt8 Top100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `st_int8_official` | `ok` | 0.99509 | 1.00000 | 0.99704 | 0.97265 | 0.97286 |
