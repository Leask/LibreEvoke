# Security Policy

## Supported Versions

Security fixes are developed against the current extension version declared in
`ii42.control`. Older versions may require an upgrade before a fix can be
applied.

## Reporting A Vulnerability

Do not open a public issue for a suspected vulnerability. Use the repository's
private GitHub security-advisory workflow and include:

- the affected II-42 and PostgreSQL versions;
- operating system and architecture;
- the smallest reproducible SQL or deployment sequence;
- expected and observed behavior;
- whether untrusted database roles can trigger the issue;
- any crash, data-integrity, privilege, or information-disclosure impact.

Maintainers will acknowledge the report, reproduce it in an isolated
environment, and coordinate disclosure after a fix and regression test are
available. Never include production credentials, model secrets, or private
corpus data in a report.
