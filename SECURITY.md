# Security Policy

## Supported Versions

Security fixes are released as SemVer patch/minor updates on the current release line (`0.4.x`).

| Release Line | Supported |
| :--- | :--- |
| Latest minor release (`0.4.x`) | Yes |
| Older minor releases (`< 0.4.0`) | No — upgrade to the latest release |

## Supply-Chain & Release Verification

Every tagged release (`vX.Y.Z`) published via `.github/workflows/release.yml` includes:

- **Checksum manifest** (`SHA256SUMS.txt`) covering the Python wheel (`.whl`), sdist (`.tar.gz`), Git source tarball (`-src.tar.gz`), Arch Linux package (`.pkg.tar.zst`), and CycloneDX SBOM (`.cdx.json`).
- **GitHub Artifact Attestations (SLSA Build Provenance)** generated via `actions/attest-build-provenance`.
- **CycloneDX JSON SBOM** generated via checksum-verified Trivy (`ci-tools.env`) and attested via `actions/attest-sbom`.

Verify any downloaded release artifact with the GitHub CLI:

```bash
# Verify SHA-256 checksums
sha256sum -c SHA256SUMS.txt --ignore-missing

# Verify SLSA build provenance attestation
gh attestation verify llama_handler-*.whl --owner jtiemer

# Verify CycloneDX SBOM attestation
gh attestation verify llama_handler-*.whl \
  --owner jtiemer \
  --predicate-type https://cyclonedx.org/bom
```

## Runtime Security Hardening

- **Loopback-only by default**: `llama-handler` binds inference servers strictly to `127.0.0.1` unless `--lan` is explicitly requested.
- **Fail-closed remote access**: Radiance `--lan` requires `RADIANCE_API_KEY` (passed via `-e RADIANCE_API_KEY`, never embedded in YAML or `CreateCommand` argv) unless `--allow-keyless-lan` is explicitly passed. For LAN/VPN TLS access, use the bundled Caddy reverse proxy (`llama-handler reverse-proxy`, `llama-paddock` network, Bearer auth, blocked `/radiance/admin/*` and `/radiance/diagnostics*`).
- **Secret hygiene**: Local secrets, `.env` / `proxy.env`, generated certs, and user model configs are excluded via `.gitignore`, and `llama_handler.metrics.redact` strips sensitive flags and headers before persisting Parquet config snapshots.
- **Offline model loading**: Containers run with `HF_HUB_OFFLINE=1` and mount Hugging Face caches and generated configs read-only (`:ro`).

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via
[GitHub Private Vulnerability Reporting](https://github.com/jtiemer/llama-handler/security/advisories/new)
rather than opening a public issue.

Include:
- Affected `llama-handler` version (`llama-handler --version`) or commit SHA
- Minimal reproduction steps or configuration snippet (redacting any secrets)
- Potential impact and any suggested remediation

You can expect an initial acknowledgement within 5 business days and coordinated disclosure once a fix or mitigation is verified.
