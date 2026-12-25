# Caddy TLS Reverse Proxy (`llama-handler reverse-proxy`)

`llama-handler` bundles a first-class Caddy TLS reverse proxy under `src/llama_handler/reverse_proxy/` (shipped
directly in Python wheels and Arch AUR packages — no git checkout required). It provides a single TLS-terminated
HTTPS entrypoint in front of **Radiance** and **`llama.cpp`** on the shared `llama-paddock` container network.

For architectural rationale, see [ADR-002](architecture/002-tls-proxy-and-network-isolation.md).

## Security & Routing Properties

- **Shared `llama-paddock` bridge network (`dns_enabled: true`)**: Caddy resolves backends strictly by container name
  (`radiance:8080`, `llama-rocm:8080`). Stopping either container removes its DNS record (`NXDOMAIN`), yielding a
  fail-fast OpenAI-compatible HTTP `503 Service Unavailable` (`"code": "resource_unavailable"`, `Retry-After: 5`)
  in `< 30 ms`.
- **Unified `/v1/*` active-engine route**: Proxies to `radiance:8080` first (`lb_policy first`) and falls back to
  `llama-rocm:8080` automatically when only `llama.cpp` is running. Explicit `/radiance/v1/*` and `/llamacpp/v1/*`
  routes remain available for targeted queries.
- **Strict loopback isolation**: Backend containers publish host ports only on `127.0.0.1:8080` (never `0.0.0.0`),
  so remote clients cannot bypass TLS or authentication.
- **Fail-closed Bearer authentication**: Every proxied request requires `Authorization: Bearer $LLM_PROXY_API_KEY`
  (`401` JSON otherwise).
- **Admin endpoint isolation**: `/radiance/admin/*` and `/radiance/diagnostics*` are unconditionally blocked on the
  reverse proxy with HTTP `403`.
- **Pinned Caddy image**: `docker.io/library/caddy:2.11.9-alpine` (aligned with `ci-tools.env` and
  `jtiemer/perfectly-good-fuseki`).

## 1. Quickstart (One-Time Host Setup)

1. **Initialize the network, Caddyfile, `0600` secrets, and Podman Quadlet:**
   ```bash
   llama-handler reverse-proxy init --remote-host myhost.fritz.box
   ```
   This creates `llama-paddock`, writes `~/.config/llama-handler/Caddyfile`, generates 32-byte hex keys in
   `~/.config/llama-handler/proxy.env` (`0600`), creates `~/.config/llama-handler/proxy-client.sh` (`0600`), and
   installs `~/.config/containers/systemd/caddy-llm.container` (on Podman).

2. **Attach `llama-handler` backends to `llama-paddock`:**
   Add `network: llama-paddock` at the top level of `~/.config/llama-handler/models-config.yaml` (or pass
   `--network llama-paddock` / `LLAMA_HANDLER_NETWORK=llama-paddock`).

3. **Start the reverse proxy (and enable user linger for boot persistence):**
   ```bash
   llama-handler reverse-proxy start
   loginctl enable-linger "$USER"
   llama-handler reverse-proxy status
   ```
   *(Uses the rootless Podman Quadlet `caddy-llm.service` via `systemctl --user` when installed — view logs with
   `journalctl --user -u caddy-llm.service`; automatically falls back to direct `podman`/`docker` container
   management on Docker or non-systemd hosts.)*

4. **Export Caddy's public root CA (`TLS_MODE=internal`) and verify end-to-end:**
   ```bash
   llama-handler reverse-proxy export-ca
   llama-handler reverse-proxy verify
   ```
   To automatically load `LLM_PROXY_API_KEY`, `RADIANCE_API_KEY`, and CA trust env vars in interactive shells, source
   `~/.config/llama-handler/proxy-client.sh` from `~/.bashrc` or `~/.zshrc`.

## 2. Optional: Binding Standard Port `:443` (Rootless Podman)

Rootless Podman defaults to `net.ipv4.ip_unprivileged_port_start=1024`, so `:8443` works without root. To bind `:443`:

```bash
echo 'net.ipv4.ip_unprivileged_port_start=443' | sudo tee /etc/sysctl.d/99-podman-unprivileged-ports.conf
sudo sysctl --system
```

Then re-initialize or update `PROXY_HTTPS_PORT=443` in `~/.config/llama-handler/proxy.env` and `PublishPort=443:443/tcp`
in `~/.config/containers/systemd/caddy-llm.container`, and run `llama-handler reverse-proxy restart`.

## 3. Onboarding Remote Clients

1. **Name resolution**: Ensure `PROXY_REMOTE_HOST` resolves on the client via LAN DNS (e.g. FritzBox / VPN),
   Tailscale/NetBird DNS, or `/etc/hosts`.
2. **CA trust (`TLS_MODE=internal` only)**: Copy **only** `~/.config/llama-handler/certs/caddy-root.crt` (never any
   private key) to the remote machine:
   - **Arch / Fedora / RHEL**:
     ```bash
     sudo cp caddy-root.crt /etc/ca-certificates/trust-source/anchors/llama-handler-caddy-root.crt
     sudo update-ca-trust
     ```
   - **Debian / Ubuntu**:
     ```bash
     sudo cp caddy-root.crt /usr/local/share/ca-certificates/llama-handler-caddy-root.crt
     sudo update-ca-certificates
     ```
   - **Node / Bun / Python (no sudo)**:
     Set `NODE_EXTRA_CA_CERTS=/path/to/caddy-root.crt` and `SSL_CERT_FILE=/path/to/ca-bundle.crt` (combined system +
     Caddy public CA bundle).
3. **OpenAI-compatible client endpoints**:
   - **Unified (prefers Radiance, falls back to `llama.cpp`)**: `https://<PROXY_REMOTE_HOST>:8443/v1`
   - **Radiance (explicit)**: `https://<PROXY_REMOTE_HOST>:8443/radiance/v1`
   - **`llama.cpp` (explicit)**: `https://<PROXY_REMOTE_HOST>:8443/llamacpp/v1`
   - **Header**: `Authorization: Bearer <LLM_PROXY_API_KEY>`

## 4. Rotating API Keys & Post-Upgrade Verification

1. Generate new 32-byte hex keys (`openssl rand -hex 32`) and update `LLM_PROXY_API_KEY` (and `RADIANCE_API_KEY` if
   rotated) in `~/.config/llama-handler/proxy.env`.
2. Restart Caddy (`llama-handler reverse-proxy restart`) and, if `RADIANCE_API_KEY` changed, export the new key and
   recreate Radiance (`llama-handler create radiance --replace`).
3. Verify end-to-end (including optional live stop → `503` → start → `200` recovery with zero Caddy restart):
   ```bash
   llama-handler reverse-proxy verify
   llama-handler reverse-proxy verify --test-recovery radiance
   ```
