# L3.5c: first-occurrence teacher pilot and custody

2026-12-29 UTC, before real inventory or any pilot. [Source rules](l3-5-inventory.md)
and [paired decision](l3-5-batching.md) stand. This is not a quality screen.
CPU inventory and GPU pilot are separate, sequential jobs. No execution while
te3301 or another writer holds either lock. Do not open sealed data or queries.

## Preflight and limits

- Stage one identical, reviewed package twice under fresh tg35NN (CPU)
  and th35NN (GPU) run IDs. Independently hash all files before launching.
  Only the document collection and the u3001/e3001 summary witnesses are
  corpus inputs. Use the existing f3001 records reader and d8803 teacher
  helpers under frozen package hashes. Never call the parent experiments.
  Use the pinned L1 loader and its original pins. Resolve the old import
  paths explicitly: Rio's Transformers in text-v1/pkg differs from the
  version in the base environment. No downloads, unpinned weights or
  model changes. Use private directories and an offline environment; if
  ClearML becomes reachable require tracking review before proceeding.
- Both supervisor and worker retain L2/gpu0.lock then L3/supply.lock for
  the whole run. Nonblocking; no automatic retry, append, overwrite or
  stealing. Require a single CPU, nice 15, one numerical thread, offline
  GPU 0 only when needed. Never start a second job on a busy GPU. Abort
  our job on contention, stop markers, missing supervision or drift.
- CPU: wall 1,200 s, CPU 900 s, process RSS below 6 GiB, available RAM
  and disk at least 16 GiB. GPU: wall and CPU 7,200 s (old reference
  projection ~1,227 s per arm, allowing for cold model verification and
  slower Chinese inputs); peak allocated at most 22 GiB, free VRAM above
  21 GiB after CUDA init before loading, RSS below 32 GiB. Start with
  at least 32 GiB available host RAM; retain at least 8 GiB and 16 GiB
  free disk during inference. No full-cache time grant. Keep any failure.
- Recheck name, source, parent packages, locks, resource controls, exact
  matching suite and no skips before running. The CPU supervisor must
  exit cleanly. Require separately supplied receipt AND supervisor exit
  pins before GPU admission. Validate log, markers, run identity, limits,
  mapping bytes, ordered input sequence, hashes and offsets. Reject any
  unrecognized result, failed or incomplete custody. Re-read the collection
  through the independent reader, without opening any other split.

## Numerical screen and handoff

Use the pinned original WeMM probe (synthetic strings only) and a synthetic
document warm-up. Use the exact loader's processor to compare each pilot
input to e3001's template and tokenizer, including embedding terminator,
mask, position shape and input IDs. This untimed check cannot substitute for
actually predicting lengths inside each timed challenger. Any ID discrepancy
stops the pilot. The sole allowed duplicate model forward on real inputs is
the defined character/token comparison. A numerical difference ends that
branch, not the reference. Capture durable, immutable reference windows
only, with input, permutation, vector and file digests and a manifest chain.
Record unmatched windows as reference only, not zero-time paired wins.

Check every vector, slot range, input digest and file after reopening. Only
a separately authenticated completed pilot qualifies for automatic reuse.
Interrupted work is preserved but requires independent partial-run review;
never blindly resume a prefix. Verify that the complement of the 16
accepted windows in the fixed full schedule covers every other slot exactly
once, including the leading three stages and short tail. Use synthetic
failures for altered orders, missing or extra files, wrong role, vector bit
flips, wrong processor, weak anchors, corrupt log, false success, locks and
forced early exit. Report GPU results and the decision only after actual
execution; synthetic tests cannot authorize switching batch order.
