# L3.6f: revalidate the document audit before the GPU pilot

2026-12-29 UTC. Predeclared local, synthetic, serial CPU test only. Extends
[L3.6d](../l3-6-wait.zh.md) without changing its helper or the five pinned
packages. No real documents, questions, ranking, GPU or remote launch.
No change to any model, budget, acceptance criterion or terminal format.

- Hypothesis: after valid tx, ty and tg exits, the original th admission
  still passes if the ty replay is revoked. Reproduce using the real local
  synthetic supervisor fixtures and a new ty stop marker. If the old check
  already refuses, do not add a second mechanism.
- If confirmed, require a fresh verification of the specific zero-drift
  audit, tx/ty waits, ancestry and projection from the approved tg launch,
  under both review locks before creating a th claim. Bind the mapping to
  the correct launcher, CPU and order. Keep the same independent five pins
  and direct wait. Reject before consuming the run name or spawning.
- Controls: unchanged chain passes; revoked tx or ty, altered prior bytes,
  modified approval, changed wait or source, out-of-order history, stopped
  mapping, busy lock or GPU all refuse. Verify the approved pilot command,
  its isolated environment and the actual outer wait; emulate only the
  pilot device and supervisor payload. Test no reuse after an attempt.
- Test only the launch boundary. A later stop cannot retroactively cancel
  a running worker. A successor must recheck this chain on its own.
  Passing the rehearsal is not a pilot result or permission to chain jobs.
