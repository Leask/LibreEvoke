# L2.88: continuation after a verified host restart

Addendum to the [capture](l2-88-reference.md), [score](l2-88-score.md) and
[joint](l3-0-replay.md) prelocks. It changes the executable identities
after an actual interruption, not any arm, ranking rule, training, topic,
bootstrap, cost or success condition. No recovery by the waiting process.
The original d8801/d8802 and j3001 packages remain immutable; no synthetic
terminal receipt. Replay order: d8803, d8804, review, j3002.

## Evidence before recovery (UTC, 2026-12-28)

- At 23:10:49 the serial readback verified 136 contiguous sidecars and
  their named payloads totalling 1,124,177,648 bytes. Ordered raw sidecar
  SHA256 50c1f279c4dbb3ab9ab144ad7597346f8a0542d48a8ba8b304432c56d2823bca,
  including the prior recorded 121-file prefix. This last pre-boot digest
  was captured in the task log; this addendum is written after the boot.
- At 23:15:27 uptime showed a 23:12:02 boot. No tmux, no GPU compute PID,
  neither L2 lock held, neither old process, neither success nor failure
  marker, and two zero-length files at 068608. No d8802 result. No cause
  inferred. RAID1 [UU], GPU idle, time sync subsequently confirmed.
  Post-boot hashes agree. Prior lock SHA256
  454d05e4fd5b0315ebd0b9cd9f22ee3613bb92850dcf873ffac5c7ad0f700a3d.
  Post-boot mapping and log pins are not pre-boot SHA witnesses; require
  independent reconstruction of the map and exact prior budget lines.
- d8803 is a new exact continuation under the same exclusive GPU0 lock.
  Recheck originals, model, outputs, numeric shape and norm, positions,
  slot map, input inventory, dependencies, loader and versions. Only read
  j6611 metadata and corpus, not its reserved queries or labels. Snapshot
  verified files only, via COW reflinks with independent inodes. Fail on
  any discrepancy, changed inventory or new occupancy. Repeat the eight
  historical anchors and the two solo checks against the saved vectors
  as validation, never as replacement vectors. Retain threshold .998.
- Retain the original 279,210 schedule. Skip only the 136 intact windows
  [0,68608); first new window [68608,69120), 412 new windows in total.
  Use original batch four, FP32 and clipping. Checkpoint each new pair
  with fsync. Private offline receipts if the internal tracker is down.
- Charge 9,900 seconds for the first job (rounded up from the interval
  from 20:31:16 to the boot) against the original 18-hour total; downtime
  is not GPU use. Retain original early gates and timing entries. New
  timing entries include this conservative charge. Recheck projected
  remaining time at +512 and +4096, and absolute time, 22 GiB peak and
  headroom on each new block. Peak is the maximum **observed** across
  runs; d8801's last printed value is from 65536. Unlogged peak details
  and the final in-memory timer were lost, not claimed as measured.
  Intermediate guard checks had to pass to enter the subsequent block.
- Only accept a new complete d8803 receipt after full validation and lock
  release. Require new lock and package pins and the explicit recovery
  evidence in d8804. The waiting process cannot initiate a GPU run.
  Independently verify all 21 contrasts before j3002. The sealed sets are
  still closed. No L3 model selection on these development queries.
