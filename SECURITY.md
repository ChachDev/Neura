# Security Policy

Neura is an experimental alpha project. Its security boundaries and runtime protections are still evolving.

## Supported Versions

Security fixes target the latest code on the `main` branch. Older commits, releases, and binaries do not receive separate security backports.

## Reporting a Vulnerability

Please report vulnerabilities privately through GitHub’s private vulnerability reporting feature for this repository, if enabled.

If private reporting is unavailable, open an issue titled **“Private security contact requested”** without technical details. A maintainer can then arrange a private reporting channel.

Do not disclose vulnerability details, exploits, credentials, or sensitive data in public issues or pull requests.

Please include:

- The affected version or commit.
- Your operating system and relevant backend details, such as CUDA version and GPU model.
- A minimal reproduction, using synthetic data where possible.
- The expected behavior, actual behavior, and potential security impact.

Reports are reviewed on a best-effort basis. Fixed response and resolution deadlines are not guaranteed. Please coordinate public disclosure with the maintainer.

## Security Boundaries

Neura is **not a process sandbox**. Type checking, shape validation, and execution budgets do not provide operating-system isolation or strict limits on process memory or GPU memory.

Run untrusted Neura programs in an isolated environment with restricted permissions and no access to sensitive files or credentials. Treat imported projects, datasets, weights, and checkpoints as untrusted input.

Passing tests or dependency checks does not establish that a build is free of vulnerabilities.
