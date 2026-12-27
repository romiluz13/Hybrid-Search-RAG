# Security Policy

## Supported Versions

We actively support security updates for the following versions:

| Version | Supported |
|---|---|
| 1.x | Yes |
| 0.4.x and older | No |

## Reporting a Vulnerability

We take security vulnerabilities seriously. If you discover a security issue, please report it responsibly.

### How to Report

**DO NOT** create a public GitHub issue for security vulnerabilities.

Instead, report it privately on GitHub: open the [Security tab](https://github.com/romiluz13/Hybrid-Search-RAG/security) and choose **Report a vulnerability**. Only the maintainer can read it.

This is a personal project by Rom Iluz, not a MongoDB product, so please do not send reports about it to MongoDB.

### What to Include

Please include as much of the following information as possible:

- **Type of vulnerability** (e.g., injection, authentication bypass, data exposure)
- **Location** - Full path to the affected source file(s)
- **Configuration** - Any special configuration required to reproduce
- **Steps to reproduce** - Step-by-step instructions
- **Proof of concept** - Code or commands that demonstrate the issue
- **Impact** - What an attacker could achieve

### Response Timeline

- **Initial Response**: Within 48 hours
- **Status Update**: Within 7 days
- **Resolution Target**: Within 30 days (depending on severity)

### What to Expect

1. **Acknowledgment** - We'll confirm receipt of your report
2. **Assessment** - We'll evaluate the vulnerability and determine severity
3. **Updates** - We'll keep you informed of our progress
4. **Fix** - We'll develop and test a fix
5. **Disclosure** - We'll coordinate disclosure timing with you
6. **Credit** - We'll credit you in the release notes (unless you prefer anonymity)

## How this project handles data

- Settings hold keys as secrets, so they do not show up in logs or error messages.
- Tenant scopes are applied inside every search and again on the live data.
- The API refuses to listen publicly without a key. The MCP server only reads, unless you start it with `--allow-writes`.
- Retrieved text is given to the model as data, and the agent's tools can only read. A model can still be misled by hostile documents, so review what you ingest.
