# Caddy TLS Reverse Proxy for `llama-handler`

Provides a single TLS-terminated HTTPS entrypoint in front of `llama-handler`-managed **Radiance** (`/radiance/v1/*`) and **`llama.cpp`** (`/llamacpp/v1/*`) containers on a shared Podman network (`llama-paddock`), plus a unified active-engine endpoint (`/v1/*`) that automatically prefers Radiance over `llama.cpp`.

## Architecture & Security Properties

- **Shared `llama-paddock` bridge network (`dns_enabled: true`)**: Caddy resolves backends strictly by container name (`radiance:8080`, `llama-rocm:8080`). Stopping either container removes its DNS record (`NXDOMAIN`), so Caddy returns an OpenAI-compatible HTTP `503 Service Unavailable` (`"code": "resource_unavailable"`, `Retry-After: 5`) in `< 100 ms` rather than hanging or misrouting to the other engine.
- **Unified `/v1/*` active-engine route**: Routes to `radiance:8080` first (`lb_policy first`) and falls back to `llama-rocm:8080` automatically when only `llama.cpp` is running (while explicit `/radiance/v1/*` and `/llamacpp/v1/*` routes remain available).
- **Strict loopback isolation**: Backend containers publish host ports only on `127.0.0.1:8080` (never `0.0.0.0`), so remote clients cannot bypass TLS or authentication.
- **Fail-closed Bearer authentication**: Every proxied request requires `Authorization: Bearer $LLM_PROXY_API_KEY` (unauthenticated requests receive HTTP `401`).
- **Admin endpoint isolation**: `/radiance/admin/*` and `/radiance/diagnostics*` are unconditionally blocked on the proxy with HTTP `403`. Use `llama-handler` locally against `http://127.0.0.1:8080` for fleet administration.
- **Pinned Caddy image**: `docker.io/library/caddy:2.11.9-alpine` (aligned with `jtiemer/perfectly-good-fuseki`).

## 1. One-Time Host Setup (Rootless Podman Quadlet)

1. **Create `llama-paddock` and audit loopback isolation:**
   ```bash
   ./ops/llm-proxy/setup-network.sh
   ```

2. **Configure `llama-handler` to attach backend containers to `llama-paddock`:**
   Add `network: llama-paddock` at the top level of `~/.config/llama-handler/models-config.yaml` (or pass `--network llama-paddock` / `LLAMA_HANDLER_NETWORK=llama-paddock`).

3. **Create runtime Caddy config & secrets (`0600`, never committed to git):**
   ```bash
   mkdir -p ~/.config/llama-handler ~/.config/containers/systemd
   cp ops/llm-proxy/Caddyfile ~/.config/llama-handler/Caddyfile
   cp ops/llm-proxy/proxy.env.example ~/.config/llama-handler/proxy.env
   chmod 600 ~/.config/llama-handler/proxy.env
   ```
   Edit `~/.config/llama-handler/proxy.env` to set:
   - `PROXY_REMOTE_HOST` (e.g. `myhost.fritz.box` or `llm.example.com`)
   - `LLM_PROXY_API_KEY` (`openssl rand -hex 32`)
   - `RADIANCE_API_KEY` (`openssl rand -hex 32`, exported in your shell so `llama-handler` CLI can administer Radiance over `127.0.0.1:8080`)

4. **Install and start the Podman Quadlet systemd user service:**
   ```bash
   cp ops/llm-proxy/caddy-llm.container ~/.config/containers/systemd/caddy-llm.container
   systemctl --user daemon-reload
   systemctl --user start caddy-llm.service
   systemctl --user is-active caddy-llm.service
   ```
   To keep the proxy running across reboots without an interactive login session:
   ```bash
   loginctl enable-linger "$USER"
   ```

   *(Alternative without systemd: `podman compose -f ops/llm-proxy/compose.yaml --env-file ~/.config/llama-handler/proxy.env up -d`.)*

5. **Export Caddy's public root CA (`TLS_MODE=internal`) and verify end-to-end:**
   ```bash
   ./ops/llm-proxy/export-ca.sh
   ./ops/llm-proxy/verify.sh
   ```

## 2. Optional: Binding Standard Port `:443` (Rootless Podman)

Rootless Podman defaults to `net.ipv4.ip_unprivileged_port_start=1024`, so `:8443` works without root. To bind `:443` instead:

```bash
echo 'net.ipv4.ip_unprivileged_port_start=443' | sudo tee /etc/sysctl.d/99-podman-unprivileged-ports.conf
sudo sysctl --system
```

Then set `PROXY_HTTPS_PORT=443` in `~/.config/llama-handler/proxy.env`, update `PublishPort=443:443/tcp` in `~/.config/containers/systemd/caddy-llm.container`, and run `systemctl --user daemon-reload && systemctl --user restart caddy-llm.service`.

## 3. Onboarding Remote Clients

1. **Name resolution**: Ensure `PROXY_REMOTE_HOST` resolves on the client via LAN DNS, Tailscale/NetBird DNS, or `/etc/hosts`.
2. **CA trust (`TLS_MODE=internal` only)**: Copy **only** `~/.config/llama-handler/certs/caddy-root.crt` (never any private key) to the remote machine:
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
     Set `NODE_EXTRA_CA_CERTS=/path/to/caddy-root.crt` and `SSL_CERT_FILE=/path/to/ca-bundle.pem` (combined system + Caddy CA bundle).
3. **OpenAI-compatible client endpoints**:
   - **Unified (prefers Radiance, falls back to `llama.cpp`)**: `https://<PROXY_REMOTE_HOST>:8443/v1`
   - **Radiance (explicit)**: `https://<PROXY_REMOTE_HOST>:8443/radiance/v1`
   - **`llama.cpp` (explicit)**: `https://<PROXY_REMOTE_HOST>:8443/llamacpp/v1`
   - **Header**: `Authorization: Bearer <LLM_PROXY_API_KEY>`

## 4. Rotating API Keys

1. Generate new 32-byte hex keys (`openssl rand -hex 32`) and update `LLM_PROXY_API_KEY` (and `RADIANCE_API_KEY` if rotated) in `~/.config/llama-handler/proxy.env`.
2. Restart Caddy:
   ```bash
   systemctl --user restart caddy-llm.service
   ```
3. If `RADIANCE_API_KEY` changed, export the new value in your shell and recreate the Radiance container:
   ```bash
   llama-handler create radiance --replace
   ```
4. Update client env/configs with the new `LLM_PROXY_API_KEY` and re-run `./ops/llm-proxy/verify.sh`.

## 5. Post-Upgrade Verification

After upgrading Radiance or `llama.cpp` images (`llama-handler update radiance` / `llama-handler update llama-rocm`), re-run:

```bash
./ops/llm-proxy/verify.sh
```

To verify stop → fail-fast `503` → automatic `200` recovery without restarting Caddy:

```bash
./ops/llm-proxy/verify.sh --test-recovery radiance
```
