# Architecture Overview

`llama-handler` orchestrates local AMD GPU LLM inference engines (**llama.cpp** on ROCm/Vulkan and **Radiance** on
ROCm) as rootless Podman (or Docker) containers driven from one declarative YAML file.

## End-to-End System Flow

```mermaid
flowchart LR
    CFG["~/.config/llama-handler/<br/>models-config.yaml"] -->|"Jinja2 + atomic os.replace()"| GEN["Rendered configs<br/>radiance.yaml / presets.ini / llama-webui.json"]
    HF["~/.cache/huggingface/hub<br/>(hf CLI downloads only)"] -->|":ro + HF_HUB_OFFLINE=1"| ENG
    GEN -->|":ro parent dir mounts"| ENG["Active Engine Container<br/>radiance OR llama-rocm OR llama-vulkan<br/>(127.0.0.1:8080 + llama-paddock)"]
    CLI["llama-handler CLI<br/>(lha)"] -->|"lifecycle, idle-check,<br/>CPU EPP, admin API"| ENG
    CLI -->|"incremental log parse"| PQ["Parquet Metrics +<br/>Redacted Config Snapshots"]
    ENG <-->|"container DNS<br/>(NXDOMAIN -> 503)"| CADDY["Caddy TLS Proxy<br/>(caddy-llm.service :8443)<br/>/v1/*, /radiance/*, /llamacpp/*"]
    CLIENT["Local / LAN / VPN Clients<br/>(OMP, OpenAI SDKs)"] -->|"HTTPS + Bearer token"| CADDY
```

## Core Design Principles

1. **Single source of truth**: Every model, hardware reserve, network binding, and engine default is declared once in
   `models-config.yaml`; engine configs (`radiance.yaml`, `presets.ini`, `llama-webui.json`) are generated
   deterministically and never hand-edited.
2. **Offline, read-only container runtime**: Inference containers mount the shared Hugging Face cache and generated
   configs read-only (`:ro`) with `HF_HUB_OFFLINE=1`. Downloads happen exclusively through the `hf` CLI on the host.
3. **Single-GPU safety**: On a single GPU, `llama-handler` enforces idle-checked mutual exclusion between engines
   (`use`/`start`/`update`), waits out kernel `TIME_WAIT` sockets, and health-gates `/health` before reporting ready.
4. **Fail-closed networking**: Backends bind `127.0.0.1` by default. Remote TLS/HTTPS access is terminated by an
   independent Caddy reverse proxy on `llama-paddock` with Bearer authentication, blocked admin routes, and fail-fast
   HTTP `503` responses when a backend is stopped.
5. **Zero-dependency runtime core**: The core CLI depends only on `PyYAML` and `Jinja2` (`pyarrow` is optional for
   Parquet metrics); shell tab-completion (`_complete`) runs in `<50 ms` by bypassing heavy imports.

## Architecture Decision Records (ADRs)

| ADR | Decision | Status |
| :--- | :--- | :--- |
| [ADR-001](001-master-config-and-offline-cache.md) | Single Master YAML, Strict Offline HF Cache Resolution & Atomic Parent-Directory Reloads | Implemented |
| [ADR-002](002-tls-proxy-and-network-isolation.md) | Caddy TLS Reverse Proxy, `llama-paddock` Isolation & Unified `/v1/*` Active-Engine Routing | Implemented |
| [ADR-003](003-hardware-reserves-and-host-tuning.md) | Hardware Profiles, Memory Reserves & Rootless Host Tuning (`RLIMIT_MEMLOCK` + CPU EPP) | Implemented |

## Package Layout

See [docs/usage.md#package-architecture](../usage.md#package-architecture) for the per-module breakdown of
`src/llama_handler/`.
