# llama-handler

Single-file CLI (Python 3, stdlib only) for managing llama.cpp
`llama-server` deployments running in **podman** containers on AMD ROCm or
Vulkan, plus live model management against the server's model-router HTTP API
(`presets.ini`-driven load/unload/hot-reload).

## Requirements

- `podman`
- AMD GPU with ROCm support, or a Vulkan-capable GPU
- A Hugging Face cache directory containing downloaded GGUF models and a
  `presets.ini` (default: `~/.cache/huggingface/presets.ini`)

## Usage

Global options may appear before or after the subcommand:

```
./llama-handler [--host HOST] [--port PORT] [--hf-cache DIR] [--preset-file NAME] <command> ...
```

Common flow:

```bash
./llama-handler create rocm      # create & start the ROCm server container
./llama-handler models           # list router models with index numbers
./llama-handler load 3           # load model #3 and wait until loaded
./llama-handler reload           # hot-reload presets.ini
./llama-handler status           # container states + server reachability
```

## Commands

| Command | Description |
|---|---|
| `capabilities` (`caps`, `help-all`) | Overview of supported commands and defaults, generated from the parser; `capabilities <command>` prints that command's full help |
| `status` | Container states (rocm/vulkan), published ports, and server reachability |
| `create <rocm\|vulkan>` | Create & start container with GPU devices, HF cache, `presets.ini`. Options: `--models-max`, `--memory-margin`, `--replace`, `--lan`, `--restart`, `--extra` |
| `start <rocm\|vulkan>` | Start an existing stopped container |
| `stop <rocm\|vulkan>` | Stop a running container |
| `restart <rocm\|vulkan>` | Restart an existing container |
| `remove <rocm\|vulkan>` | Remove an existing container (`podman rm -f`) |
| `logs <rocm\|vulkan>` | Show container logs (`--tail N` recent lines, `--follow`/`-f` to stream) |
| `update <rocm\|vulkan>` | Pull latest image and recreate the container (preserving previous args; `--reset-args` to use defaults) |
| `models` (`list`, `ls`) | List available models with index numbers, status, source, sidecars (`--reload` to reload `presets.ini` first; `--json` for raw JSON) |
| `load <num\|id>` | Load a model by number or ID (`--no-wait`, `--timeout`) |
| `unload <num\|id>` | Unload a running model (`--no-wait`, `--timeout`) |
| `reload [num\|id]` | Without arg: hot-reload `presets.ini`. With arg: unload, reload presets, load again |

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_HANDLER_HOST` | `127.0.0.1` | llama-server API host |
| `LLAMA_HANDLER_PORT` | `8080` | llama-server API / container port |
| `LLAMA_HANDLER_HF_CACHE` | `~/.cache/huggingface` | Host Hugging Face cache directory |

## Notes

- By default the port is published on `127.0.0.1` only. `create --lan` (or
  `update --reset-args --lan`) binds `0.0.0.0` instead — llama-server has no
  API authentication, so only do that on trusted networks.
- `create` and `update` (rebuild path) fail fast when the preset file is
  missing on the host, printing the exact expected absolute path.
- `create`/`update --restart[=POLICY]` sets a podman restart policy (bare
  `--restart` = `unless-stopped`); the `podman-restart` service must be enabled
  (rootless: `systemctl --user enable --now podman-restart.service`).
- Model commands (`models`, `load`, `unload`, `reload`) fall back to a running
  container's published port when the configured `--port` is unreachable; a note
  is printed when this happens.

## Docs

- [`docs/roadmap.md`](docs/roadmap.md) — known findings (F1–F13) and the phased
  improvement plan.