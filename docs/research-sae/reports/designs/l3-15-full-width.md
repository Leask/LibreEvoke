# L3.15: falsify the right document invariance

2026-12-29 UTC. Locked before any new inference. No change to the
[L3.6 acceptance requirements](l3-6-acceptance.md), producer or data.

[The original-view census](../l3-0-census.zh.md) rules out the mechanism
seen in the [short-width witness](../l3-13-batch.zh.md) for repeated
student inputs. If equal limited inputs have fewer than 509 content
tokens, both originals had exactly that content, contradicting zero raw
duplicates. At length 509 one original can end there. All marked repeats
therefore have length 512, forcing native width 512. Check the original,
not the clipped character control. Check the excess accounting against
Replay: local aliases + extra prior hits + independent re-encodings.
A repeated observation need not be another forward.

## Fixed geometry contrasts

Use only the L3.13 offline single-thread CPU model and authored English
and Chinese token streams. A, B, C, D are their four full prefixes using
offsets zero and one in each language. E, F, G, H have marked lengths
255, 256, 257, 511. D is the primary target. Keep 8 unique rows and
3,327 live tokens in each permutation. No artificial padding.

- Reference ABCDEFGH, repeat unchanged. D ends just at 2,048.
- ABCFDEGH moves D to offset 1,792. ABCEFDGH, ABCEGDFH and ABCFGDEH
  put D in the same slot starting at 2,047, 2,048 and 2,049. The first
  of these splits off exactly one token; the next two do not split.
- ABCGEDFH reverses two preceding neighbors at offset 2,048.
- Prefix ABCD and singleton D check native tail batches; do not
  attribute any change in these arms to a single factor.
- Keep a repeat of the known English 122 versus 512 padding contrast
  as a positive control. No extra input search. One verification
  from a separate process with identical receipts.

Report every arm for the common full documents, D separately, using
the same backbone, transferred hidden states, rounded pool, support and
amplitude comparisons and original Replay. Account for duplicates
without dropping positions in the production path. First require stable
identity and repetition plus a working positive control. A change in a
native full-length D192 refutes invariance **here**. It cannot establish
the exact operation responsible; no change does not certify GPU
invariance. Keep the bitwise veto even for a single differing weight.
No new corpus reads, scoring, query/label access, cache changes, GPU
or remote job. No generalization or model-selection claim.
