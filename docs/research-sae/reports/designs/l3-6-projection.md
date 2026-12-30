# L3.6b: restricted bridge from already used TRAIN inputs

2026-12-29 UTC. [Acceptance](l3-6-acceptance.md) requires an independently
pinned projection of the exact 1,280 document entries reused by L3.3.
The old inputs file also contains encoded queries and offsets and spans
2,048 fit examples. Do not use the general-purpose folder() or prefix()
readers: they read directions or parse the full array. The corpus auditor
must not itself access mixed envelopes.

- One isolated custodian, only after a separate execution lock. Only
  ta3103 and tb3101 terminal metadata and the redacted inputs.json and
  block-0-32.npz and block-32-256.npz named and hashed by those receipts.
  No other raw artifact, directions, role file, hidden slot or judgments.
  These three files are not pure document files. Their complete bytes
  necessarily pass through the digest; this is not zero mixed-file I/O.
- Only locate the first 32/256 minified record boundaries and verify both
  prefix hash witnesses. No JSON decode of input rows. Decode exactly
  document slots 1 through 5 of the first 256, never slot 0. Read dk/dw
  only from the authenticated archives, preserving original row/column
  order. Reject non-unique document keys, bad document tokens, mismatched
  layout or nonrepresentable FP16 impacts.
- Return one private document-only archive sorted by document bytes with
  parent hash, indptr, concatenated tokens, D192 keys and weights. No
  topic, direction, slate metadata or offsets; no row identifier,
  filename or individual digest in a public report. Read back and compare
  every row to its compact original. Sign off the digest externally
  before starting a separate consumer; no self-authorization.
- Validate on synthetic matrices with deliberately invalid query encodings,
  hidden tails, unreadable query arrays, row swaps and altered parent hashes.
  Do not deploy, score, train, extract live data or preempt any active job.
