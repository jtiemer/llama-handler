# Compatibility

Platform and runtime support for `llama-handler`. Summary first, details below.

## Summary

| Platform | Runtime | GPU backends | Status |
|---|---|---|---|
| Linux (bare metal) | podman | rocm, vulkan | **Supported** — first-class |
| Linux (bare metal) | docker | rocm, vulkan | Not yet — autodetect planned ([issue #13](https://github.com/jtiemer/llama-handler/issues/13)) |
| Linux under WSL2 | podman (inside WSL) | vulkan (experimental) | `/dev/dri` is visible inside WSL2; ROCm-in-WSL possible but untested |
| macOS | podman machine / Docker Desktop | — | Not usable: containers run in a VM and host GPU devices do not pass through |

## Linux

The reference platform. Requirements:

- [podman](https://podman.io) (rootless is fine) on the host.
- GPU device nodes: `/dev/kfd` + `/dev/dri` (rocm) or `/dev/dri` (vulkan), with
  the calling user in the matching device groups.
- Optional: `systemctl --user enable --now podman-restart.service` so the
  `--restart` policy survives reboots (rootless podman requirement).

## WSL2

- Install podman **inside the WSL2 distro** (not Podman Desktop for Windows —
  that targets a different setup this script does not handle).
- WSL2 exposes `/dev/dri` (D3D12 via Dozen), so the **vulkan** backend may work
  experimentally. The **rocm** backend needs a WSL-specific ROCm stack; untested.
- Windows-side tooling (Docker Desktop's WSL integration, etc.) is out of scope
  until runtime autodetection lands ([issue #13](https://github.com/jtiemer/llama-handler/issues/13)).

## macOS

- Both podman and Docker Desktop on macOS run containers inside a Linux VM.
- The VM has no `/dev/kfd` or `/dev/dri`, so `llama-handler create <backend>`
  fails when it passes `--device` flags for devices that do not exist.
- CPU-only llama.cpp works in a VM, but that is not what this script's backend
  table offers. **macOS: not supported.**

## Runtime: podman vs docker

Current state: **podman only** — the runtime is hardcoded. Docker support is
planned via autodetection ([issue #13](https://github.com/jtiemer/llama-handler/issues/13)),
which must handle these differences:

| Concern | podman | docker |
|---|---|---|
| Existence check | `podman container exists` | no equivalent — `docker container inspect` returncode |
| `--annotation run.oci.keep_original_groups=1` | supported | unknown flag — must be added conditionally |
| `Config.CreateCommand` in inspect | present (enables `update` arg replay) | absent — `update` would rebuild from defaults |
| Image name in inspect | top-level `ImageName` | `Config.Image` |
| `NetworkSettings.Ports` | same shape | same shape (port auto-detection works unchanged) |

## Network binding

- New containers publish on `127.0.0.1:<port>` (loopback only) by default.
- `--lan` opts into `0.0.0.0:<port>`; the llama.cpp server has **no API
  authentication**, so only do this on trusted networks (the script warns).
- Model commands (`models`, `load`, `unload`, `reload`) fall back to the running
  container's actual published port when the configured one is dead
  ([F7](findings.md), resolved).
- Containers created before the loopback default landed keep their original
  binding until recreated.