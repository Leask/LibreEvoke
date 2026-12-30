# L2.62a: disjoint two-source transfer panel

[Motivation](../l2-61-full-fit.zh.md) · [Earlier allocation](l2-54a-disjoint.md)

Before new rankings, identify untouched components of the same historical
NG80 TRAIN roster. Validate every previous assignment by exact regeneration.
Exclude all L2.52 and L2.54 groups, including all questions connected by
text or positive evidence. Require remaining counts FEVER=122, NQ=2733,
HotpotQA=2764. A balanced panel of 1,024 groups per source is fixed,
so use NQ and HotpotQA only, not the 122 FEVER leftovers; do not
represent this as an overall or cross-market validation. In each source,
sort remaining component IDs by SHA256 of UTF8 '26201/{id}', take first
1,024, use first TRAIN row in each (the minimum ID), assign the entire
component to ordinal mod five within source. Interleave NQ then HotpotQA.
No performance selection or replacement. Use original positive IDs.

Use the same u5201 D192 and BM25 document matrices, exact reconstruction
and Q128/64 winner checks of u5401 with stages 32, 256, 2048. Verify
roles before scoring, rebuild lexical queries with exact document-side
identity. Reuse L2.54b calibration, temperature, anchors and training
competition rules. Do not transfer any trained weights from L2.61.
No new downloads, development sets, diagnostic questions, escrow,
old query caches or sealed inputs. No promotion from this panel. Lock
training, readout and gates before generating any competition scores.
