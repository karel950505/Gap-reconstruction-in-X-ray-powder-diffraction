# Security Policy

## Supported versions

This project is pre-1.0; only the latest commit on `main` is supported with
security fixes.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Report them
privately via GitHub's ["Report a vulnerability"](https://github.com/karel950505/Gap-reconstruction-in-X-ray-powder-diffraction/security/advisories/new)
advisory workflow, or by email to the maintainer listed in `pyproject.toml`.

Include:

- a description of the issue and its impact,
- steps to reproduce (a minimal example if possible),
- affected version/commit and environment.

You can expect an acknowledgement within a reasonable time. Please allow a
coordinated disclosure window before publishing details.

## Scope

This is a local scientific-computing library. It performs no network I/O,
executes no user-supplied code, and does not deserialize untrusted data. The
most relevant risks are therefore dependency vulnerabilities and
reproducibility issues; both are monitored via Dependabot and `pip-audit` in
CI.
