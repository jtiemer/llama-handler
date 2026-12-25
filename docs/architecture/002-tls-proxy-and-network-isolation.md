# ADR-002: Caddy TLS Reverse Proxy, `llama-paddock` Isolation & Unified `/v1/*` Active-Engine Routing

- **Status**: Implemented (Epic [#58](https://github.com/jtiemer/llama-handler/issues/58), [#115](https://github.com/jtiemer/llama-handler/issues/115)–[#118](https://github.com/jtiemer/llama-handler/issues/118), [#124](https://github.com/jtiemer/llama-handler/issues/124), [#133](https://github.com/jtiemer/llama-handler/issues/133))
- **Date**: 2026-12-25

---

## Context

`llama-handler` supports multiple inference engines (`radiance`, `llama-rocm`, `llama-vulkan`) that default to plain
HTTP on `127.0.0.1:8080`. Exposing inference APIs to local agent tools, LAN machines, or VPN clients requires:

1. **TLS/HTTPS encryption and unified Bearer authentication** across both Radiance and `llama.cpp` (since
   `llama-server` has no built-in auth on `--lan` and neither engine shares one TLS/CA story).
2. **Protection of administrative endpoints**: Radiance exposes mutating `/admin/*` and `/diagnostics*` routes that
   must never be reachable by remote inference clients.
3. **Deterministic stopped-backend behavior**: On a single-GPU host, only one engine runs at a time. When a client
   queries a stopped engine, it should fail fast with an OpenAI-compatible HTTP `503` (`resource_unavailable`) rather
   than hanging or accidentally routing to the wrong engine.
4. **Zero engine-swap downtime for the proxy**: Switching between `radiance` and `llama-rocm` via `llama-handler` must
   not restart or interrupt the TLS terminator.

## Decision

1. **Decoupled, always-on Caddy proxy on user-defined network `llama-paddock`**:
   - Caddy (`docker.io/library/caddy:2.11.9-alpine`, pinned in `ci-tools.env` aligned with `jtiemer/perfectly-good-fuseki`)
     is bundled inside `src/llama_handler/reverse_proxy/` and managed via `llama-handler reverse-proxy`
     (`init`, `start`, `stop`, `restart`, `status`, `export-ca`, `validate`, `verify`). It runs independently via a
     rootless Podman Quadlet (`caddy-llm.service` + `loginctl enable-linger`) or direct container fallback, attached
     to a user-defined bridge network **`llama-paddock`** (`dns_enabled=true`).
   - `llama-handler` keeps managing GPU containers directly in Python (`--network llama-paddock` / `network: llama-paddock`
     in `models-config.yaml`) rather than delegating GPU container lifecycle to `podman-compose` (which struggles with
     mutually-exclusive engine swaps, live busy-checks, `run.oci.keep_original_groups=1`, `ulimit memlock=-1`, and
     Podman `CreateCommand` image updates).
2. **Backend loopback isolation**:
   - When `network` is set (e.g. `llama-paddock`), both `radiance` and `llama-rocm`/`llama-vulkan` attach to
     `llama-paddock` and publish host ports strictly on `127.0.0.1:8080` (never `0.0.0.0` unless `--lan` is passed).
   - Radiance binds `0.0.0.0:8080` *inside* the isolated container namespace and authenticates via `RADIANCE_API_KEY`
     (required because rootless Podman NATs host loopback connections to the bridge gateway IP).
   - When `network` is unset (default), `llama-handler` preserves `--network host` for keyless loopback Radiance admin
     routes (100% backwards-compatible).
3. **Fail-closed auth, admin blocking, unified `/v1/*` & fail-fast `503`**:
   - Caddy unconditionally returns HTTP `403` JSON for `/radiance/admin/*` and `/radiance/diagnostics*` before Bearer
     auth checks.
   - All proxied inference routes require `Authorization: Bearer {$LLM_PROXY_API_KEY}` (`401` JSON otherwise).
   - **Unified `/v1/*`**: Uses `reverse_proxy radiance:8080 llama-rocm:8080` with `lb_policy first`, `fail_duration 5s`,
     and `lb_try_duration 2s` — preferring Radiance first and automatically routing to `llama-rocm` when only
     `llama.cpp` is running.
   - **Explicit `/radiance/*` and `/llamacpp/*`**: Resolve strictly by container DNS name (`radiance:8080` /
     `llama-rocm:8080`). Stopping a container removes its DNS record (`NXDOMAIN` → Caddy `handle_errors` intercepts
     `502`/`503`/`504` and returns HTTP `503` with `Retry-After: 5` and `code: "resource_unavailable"` in `<30 ms`).
4. **Rootless port `:8443` + strict public-only CA trust**:
   - Defaults to `:8443` (works under rootless Podman's `ip_unprivileged_port_start=1024`; optional `:443` via sysctl).
   - `llama-handler reverse-proxy export-ca` exports **only** `/data/caddy/pki/authorities/local/root.crt`
     (explicitly rejecting any private key) and builds a combined system+Caddy bundle so Node/Bun/Python/`curl`
     verify TLS without `-k`/`--insecure`.
5. **Web UI Service Worker isolation**:
   - `llama-handler open` separates loopback origins (`http://127.0.0.1:8080/` for llama.cpp vs `http://localhost:8080/`
     for Radiance), and `llama.no_webui: true` (`--no-webui`) disables `llama-server`'s Svelte Service Worker when using
     Radiance's dashboard or external clients. A decoupled chat frontend container is tracked in [#125](https://github.com/jtiemer/llama-handler/issues/125).

## Consequences

- **Positive**: Remote machines can only reach TLS-terminated `:8443` with Bearer auth; engine switches via
  `llama-handler use` take effect immediately with zero Caddy restarts; single-provider clients (e.g. `https://<host>:8443/v1`)
  follow the active engine automatically.
- **Trade-off**: Running `radiance` on a bridge network (`llama-paddock`) requires `RADIANCE_API_KEY` in the shell
  environment for local `llama-handler` admin calls (`status`, `load`, `unload`, `parallel`). Future native HTTPS
  client support in `llama_handler.http_client` and SSH remote control are tracked in [#58](https://github.com/jtiemer/llama-handler/issues/58)
  and [#126](https://github.com/jtiemer/llama-handler/issues/126).
