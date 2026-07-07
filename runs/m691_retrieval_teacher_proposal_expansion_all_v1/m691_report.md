# M691 Retrieval Teacher Proposal Expansion

M691 filters M681 teacher events into proposal-source modes and runs the M683 native generated-posting evaluator with a strict top95 floor.

## Mode Summary

| Mode | Events | Queries | Rank dR | Rank dMAP | Rank safe+Recall | Support safe+Recall | Top95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 13885 | 337 | 0.000733 | 0.000328 | 29 | 29 | 1.000000 |

## Decision

M691 finds a stronger strict proposal source: `all` has 29 rank-safe safe+Recall rows. This should feed the next atom-proposal training stage.
