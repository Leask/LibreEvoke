# Historical Research Source Archive

Updated: 2026-07-26

The public source tree contains supported product, release, benchmark, and
validation tooling. Historical M-series experiments remain reproducible
evidence, but their 1,000-plus runners, trainers, oracle probes, and one-off
patches are not product entrypoints.

The historical source snapshot was frozen before removal from Git:

- source commit:
  `273832fecad72ce4cce8e9cf56fd66f237086692`;
- source file count: `1,591`;
- total bytes: `20,472,558`;
- archive manifest SHA-256:
  `8f01b3ae0adefcd959bf34328d5cb1aeaf31b79c841e8ab3e48b2268daf3dd25`;
- checksum list SHA-256:
  `571e503287dde506eefbc27a580ac3d605f0511c9fa05842a7edebdbd26387cf`.

The machine-readable [manifest](manifest.jsonl) maps each original path to its
source commit, archive key, byte size, media type, and SHA-256 digest. Formal
conclusions remain under
[`docs/research-reports`](../research-reports/README.md), while generated
evidence uses the separate
[research artifact archive](../research-artifacts/README.md).

Maintainers store the exact source archive at:

```text
/Volumes/Betty/II42-research-source/
  273832fecad72ce4cce8e9cf56fd66f237086692/
```

That path is operational storage, not a build, test, or release dependency.
To restore a historical experiment, select the original paths from the
manifest, copy their `archive_key` entries into a separate research checkout,
and verify every digest. Do not restore M-series scripts to the product tree.

The archive includes the source dependency closure and its matching research
tests, so retained production scripts and tests do not import or invoke removed
research sources. Current CI enforces that boundary.
