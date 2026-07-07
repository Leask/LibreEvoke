# M698-D Dense Boundary Atom Visibility

M698-D checks whether the M697 expanded atom interface also helps the first-stage qrels-free dense-boundary target from M653.

## Aggregate Coverage

| Mode | Rows | Atom visibility | Any-hit rows | Full-hit rows | Visible atoms | Target atoms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `support_atoms48` | 399 | 0.285356 | 399 | 1 | 4661 | 16334 |
| `support_atoms96` | 399 | 0.379393 | 399 | 1 | 6197 | 16334 |
| `support_atoms192` | 399 | 0.526142 | 399 | 1 | 8594 | 16334 |
| `support_atoms384` | 399 | 0.691686 | 399 | 4 | 11298 | 16334 |
| `support_only384` | 399 | 0.691686 | 399 | 4 | 11298 | 16334 |
| `composite_atoms192` | 399 | 0.526815 | 399 | 1 | 8605 | 16334 |
| `inference_heads24` | 399 | 0.248929 | 396 | 0 | 4066 | 16334 |

## Dense Positive Source Docs

- Positive docs: `1490`
- In native feature rows: `1229`
- In support source pool: `414`
- P1 rank <= 256: `729`
- Fused rank <= 256: `763`

## Interpretation

M698-D shows a partial dense-boundary visibility lift, but not enough to justify training without further atom admission work.

## Decision

Do not train yet; improve dense-boundary atom admission first.
