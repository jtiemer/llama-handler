# Usage

Detailed command reference and internals. Quickstart: [../README.md](../README.md).
Platform/runtime support: [compatibility.md](compatibility.md).

## Install

- Python 3.10+ (developed on 3.14), [podman](https://podman.io), no third-party
  Python dependencies.
- The script has no extension; put it on your `PATH` with a symlink or run it as
  `python3 llama-handler`:

      ln -s "$PWD/llama-handler" ~/.local/bin/llama-handler

## Global flags and environment

`--host`, `--port`, `--hf-cache`, `--preset-file` are accepted **before or after**
the subcommand (every subparser inherits them with `SUPPRESS` defaults, so the
global value wins only when given). Environment equivalents:

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_HANDLER_HOST` | `127.0.0.1` | llama-server API host |
| `LLAMA_HANDLER_PORT` | `8080` | host port |
| `LLAMA_HANDLER_HF_CACHE` | `~/.cache/huggingface` | HF cache dir, mounted into the container |

`llama-handler capabilities` prints the same list, generated from the parser —
it cannot drift.

## Commands

### `capabilities` / `caps` / `help-all`

Prints a generated overview walked from the argparse tree: commands, aliases,
options with their real help strings, and the env vars. `capabilities <cmd>`
prints that subcommand's full `--help`.

### `status`

Container state for both backends (`rocm`, `vulkan`), llama-server reachability,
and the container's actual published port(s) from `podman inspect`.

### `create <rocm|vulkan>`

Options: `--replace`, `--lan`, `--restart {unless-stopped,on-failure,always,no}`,
`--models-max N`, `--models-memory-margin MiB`, `--extra "flag value"` (repeatable;
each value is `shlex.split`, so quoted multi-flag strings work).

Behavior, in order:

1. Validate `presets.ini` exists (exact expected path in the error).
2. If the sibling backend's container holds the port, note it on stderr.
3. Build and run `podman run -d`: rocm gets `/dev/kfd` + `/dev/dri`,
   `--annotation run.oci.keep_original_groups=1`, `--security-opt seccomp=unconfined`,
   `--ipc=host`; vulkan gets `/dev/dri` only. HF cache is mounted at
   `/root/.cache/huggingface`; the server gets `--models-preset <path>` and
   `--host 0.0.0.0` (container side).
4. Publish on `127.0.0.1:<port>` by default; `--lan` publishes `0.0.0.0:<port>`
   and warns that the API has no authentication.
5. Health gate: poll `/health` for ~30 s. On failure, print the container's last
   30 log lines and exit non-zero.

### `start` / `stop` / `restart` / `remove` `<backend>`

Lifecycle passthrough (`podman start/stop/restart/rm -f`). `remove` deletes the
container; `create --replace` is the atomic alternative (rm + run in one step).

### `logs <backend>`

`--tail N` (default 50), `--follow`/`-f` to stream. Ctrl-C exits 130.

### `update <backend>`

Pulls the latest image, removes the old container, recreates it, health gate.

- By default the **saved `CreateCommand` is replayed** (podman records it in
  inspect), so the container comes back with its original arguments.
- `--reset-args` (or a missing/unreplayable recorded command) rebuilds from the
  current defaults and flags instead.
- Caveat: while replaying, new flags (`--lan`, `--restart`, `--port`, ...) are
  **not** applied — they only take effect on the rebuild path.

### `models` / `list` / `ls`

Table of models from the router API (`id`, status, source). `--json` for machine
output. If the configured port is dead but the container is running, the
container's published port is adopted automatically (with a stderr note).

### `load` / `unload` / `reload` `[target]`

- `load`/`unload`: resolve the model (exact `id` first, then 1-based index),
  `POST /models/load|/unload`, then poll `/models` until the desired state
  (bails on `failed`).
- `reload` (no target): `GET /models?reload=1` — re-reads `presets.ini`.
- `reload <target>`: unload → reload presets → **re-resolve** → load, so a model
  removed from presets in the meantime produces a clear "disappeared from
  presets.ini" error instead of a bare 404.

## Planned features (tracked as issues, design notes inside)

- [#13](https://github.com/jtiemer/llama-handler/issues/13) — runtime
  autodetection (podman preferred, docker fallback).
- [#14](https://github.com/jtiemer/llama-handler/issues/14) — aggregate llama.cpp
  logs into parquet performance metrics.
- [#15](https://github.com/jtiemer/llama-handler/issues/15) —
  `models add <user/repo>` Hugging Face download via the `hf` CLI.

## Component map (current script)

Line numbers refer to the current `llama-handler` (single file, ~700 lines).

| Component | Lines | Role |
|---|---|---|
| Config constants | 19–24 | Env overrides; `DEFAULT_PRESET_REL` |
| `ENV_VARS` / `BACKENDS` | 26–52 | Env var table for `capabilities`; per-backend devices, image, run opts |
| `die` / `run_cmd` | 55–74 | `NoReturn` error exit; subprocess wrapper propagating exit codes + stderr |
| `try_api` / `api_request` / `fetch_models` | 76–140 | urllib JSON client; `try_api` returns `None` on transport errors, extracts `error.message` from HTTP error bodies; `?reload=1` support |
| `resolve_model` | 142–152 | Exact-ID match first, 1-based index fallback |
| `wait_for_status` | 154–175 | Polls `/models` until desired state; bails on `failed` |
| `wait_for_server` / `print_container_logs` | 177–194 | `/health` poll; last-N log lines to stderr |
| `container_exists` / `container_info` / `host_ports_from_info` / `preflight_port` | 196–245 | inspect wrappers; published-port parsing; adopt running container's port when configured port is dead |
| `build_create_cmd` | 247–302 | The `podman run` argv: devices, per-backend run opts, `--restart`, mount, loopback/`--lan` publish, preset, extras |
| `cmd_capabilities` | 304–339 | Walks the argparse tree; dedupes alias subparsers |
| `cmd_status` | 341–366 | States + reachability + ports |
| `cmd_create` | 373–410 | Preset validate → sibling note → run → health gate |
| `cmd_start`/`stop`/`restart`/`remove`/`logs` | 412–456 | Lifecycle + log tailing |
| `cmd_update` | 458–507 | Pull → rm → replay saved `CreateCommand` or rebuild → health gate |
| `cmd_models`/`load`/`unload`/`reload` | 509–592 | Listing (table/JSON), load/unload with waiting, presets reload cycle |
| `_common_parser` / `build_parser` / `main` | 594–705 | Parser tree (`suppress_defaults` for subparser copies); dispatch |

## Development notes

- Syntax check: `python3 -m py_compile llama-handler`.
- The file has no `.py` extension, so unit tests import it with
  `importlib.machinery.SourceFileLoader`; container/API calls are monkeypatched
  there (no live container needed).