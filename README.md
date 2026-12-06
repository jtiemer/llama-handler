# llama-handler

A small CLI (single Python 3 file, stdlib only) for running
[llama.cpp](https://github.com/ggml-org/llama.cpp) server containers with
podman and managing their model router: create/start/stop/update/logs, and
list/load/unload models from `presets.ini` — with health-gated startup and
port auto-detection.

## Install

Requires Python 3.10+ and [podman](https://podman.io). Put it on your `PATH`:

    ln -s "$PWD/llama-handler" ~/.local/bin/llama-handler

## Quickstart

    llama-handler create rocm     # create + start (health-gated)
    llama-handler status          # containers + server reachability
    llama-handler models          # models from presets.ini
    llama-handler load 1          # load model #1 (index or exact id)
    llama-handler capabilities    # full generated overview

## Commands

| Command | Description |
|---|---|
| `capabilities` / `caps` / `help-all` | Generated overview; `capabilities <cmd>` shows that command's help |
| `status` | Container states, server reachability, published ports |
| `create <rocm\|vulkan>` | Create + start; `--replace`, `--lan`, `--restart`, `--models-max`, `--models-memory-margin`, `--extra` |
| `start` / `stop` / `restart` / `remove` | Container lifecycle |
| `logs [--tail N] [-f]` | Tail container logs |
| `update <backend>` | Pull image, recreate (replays saved args unless `--reset-args`) |
| `models` / `list` / `ls` | List models from `/models`; `--json` |
| `load` / `unload` / `reload [target]` | Load/unload models; `reload` re-reads `presets.ini` first |

Global flags `--host`, `--port`, `--hf-cache`, `--preset-file` work before **or
after** the subcommand (env: `LLAMA_HANDLER_HOST`, `LLAMA_HANDLER_PORT`,
`LLAMA_HANDLER_HF_CACHE`).

## Compatibility

| Platform | Status |
|---|---|
| Linux + podman | **Supported** (rocm and vulkan backends) |
| Linux + docker | Not yet — [issue #13](https://github.com/jtiemer/llama-handler/issues/13) |
| WSL2 (podman inside WSL) | Experimental — vulkan via `/dev/dri` |
| macOS | Not supported — no GPU passthrough into container VMs |

Details: [docs/compatibility.md](docs/compatibility.md).

## Notes

- New containers publish on `127.0.0.1` only; `--lan` opts into `0.0.0.0` (the
  API has no auth — the script warns).
- Model commands fall back to the running container's published port when the
  configured one is dead.
- Full reference: [docs/usage.md](docs/usage.md).

## Docs

- [docs/usage.md](docs/usage.md) — full command reference and internals
- [docs/compatibility.md](docs/compatibility.md) — platform/runtime matrix
- [docs/roadmap.md](docs/roadmap.md) — plan and status
- [docs/findings.md](docs/findings.md) — 2026-12-06 review findings (F1–F13)