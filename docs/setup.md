# Setup Guide

End-to-end guide for installing `llama-handler`, satisfying dependencies, configuring one-time Linux host tuning, and
running your first local LLM container.

For the supported OS/runtime matrix, AMD GPU hardware profiles, and security properties, see
[compatibility.md](compatibility.md). For full CLI flags and `models-config.yaml` reference, see
[usage.md](usage.md).

## Prerequisites & Dependencies

| Component | Requirement | Notes / Install |
| :--- | :--- | :--- |
| **Python** | Python `>= 3.10` (`PyYAML`, `Jinja2` installed automatically) | Core runtime dependency |
| **Container runtime** | **`podman`** (preferred, rootless or rootful) or **`docker`** | `pacman -S podman` / distro package manager |
| **`uv`** *(recommended for wheel/git installs)* | [`uv`](https://docs.astral.sh/uv/) | Not required when installing via Arch AUR |
| **AMD GPU drivers** | Kernel `amdgpu` + `/dev/kfd` & `/dev/dri` (ROCm) or Mesa RADV `/dev/dri` (Vulkan) | Required for GPU acceleration (`--gpu cpu` needs neither) |
| **Hugging Face CLI** *(optional, for `models add`)* | `hf` (`huggingface_hub`, or legacy `huggingface-cli`) | `uv tool install huggingface_hub` or `pacman -S python-huggingface-hub` |
| **PyArrow** *(optional, for `metrics`)* | `pyarrow >= 17.0` | `uv tool install '.[metrics]'` or `pacman -S python-pyarrow` |
| **Hardware & CPU profiling** | Linux `/sys/class/kfd`, `/sys/class/drm`, `/proc/meminfo`, `/proc/cpuinfo`, `cpufreq` | Built-in Linux sysfs/procfs (graceful fallback if absent) |

## Installation

### Option A: `uv tool install` (Git Clone or Release Wheel)

From a local clone:

```sh
uv tool install --editable .                # core CLI -> ~/.local/bin/llama-handler
uv tool install --editable '.[metrics]'     # + pyarrow for `llama-handler metrics`
```

From a downloaded GitHub Release wheel (`.whl`, with optional SLSA/SBOM verification in
[SECURITY.md](../SECURITY.md)):

```sh
uv tool install llama_handler-*.whl
# or with metrics support:
uv tool install 'llama_handler-*.whl[metrics]'
```

### Option B: Arch Linux AUR / `.pkg.tar.zst`

Install using the recipe in [`packaging/aur/PKGBUILD`](../packaging/aur/PKGBUILD) (`llama-handler-git`) or a tagged
release `.pkg.tar.zst`:

```sh
cd packaging/aur && makepkg -si
```

The Arch package automatically installs system-wide Bash/Zsh/Fish completions, the collision-safe `lha` alias
(`/etc/profile.d/llama-handler.sh`), and the `llama-handler(1)` manpage.

## One-Time Linux Host Setup

Apply these one-time host settings so rootless Podman/Docker containers access your AMD GPU cleanly and run at full
speed without swap stalls or manual `sudo`:

### 1. GPU Device Groups (`render` & `video`)

```sh
sudo usermod -aG render,video "$USER"
```

Required for `/dev/kfd` and `/dev/dri` access inside rootless containers. Log out and back in for group membership to
take effect.

### 2. Unlimited `RLIMIT_MEMLOCK` (Rootless Podman + Radiance Host Pools)

`llama-handler` passes `--ulimit memlock=-1` to Radiance, but rootless Podman cannot exceed your user session's hard
limit (often `8 MiB` by default on Arch Linux). When capped at `8 MiB`, Radiance cannot `mlock` its host-tiered
expert/n-gram pools (`Qwen4-35B-A3B`, `Mistral 5 Nano`), allowing the kernel to swap them out and causing decode stalls.

```sh
sudo install -d -m 755 /etc/security/limits.d /etc/systemd/user.conf.d
printf '%s soft memlock unlimited\n%s hard memlock unlimited\n' "$USER" "$USER" | sudo tee /etc/security/limits.d/99-llama-memlock.conf
printf '[Manager]\nDefaultLimitMEMLOCK=infinity\n' | sudo tee /etc/systemd/user.conf.d/99-memlock.conf
```

Log out and back in (or reboot), then verify:

```sh
ulimit -l   # expected: unlimited
```

*(Scoped to your user; Radiance's `host-floor-mib`, `host-headroom-mib`, and container `--memory` reserves continue
protecting host OS RAM.)*

### 3. Dynamic CPU Performance Switching (`cpu_performance_mode`)

By default (`hardware.cpu_performance_mode: auto`), `llama-handler` switches CPU frequency scaling to `performance`
while a container is running and restores your previous setting (e.g. `balance_performance` / `powersave`) once all
managed containers stop.

This works automatically without `sudo` if **either**:
- **`power-profiles-daemon`** (`powerprofilesctl`) or **`tuned`** (`tuned-adm`) is installed and running, **or**
- The `render` group has write access to `cpufreq` sysfs attributes via `systemd-tmpfiles`:

```sh
printf 'z /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference 0664 root render -\nz /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 0664 root render -\n' | sudo tee /etc/tmpfiles.d/99-cpufreq-render.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/99-cpufreq-render.conf
```

Set `hardware.cpu_performance_mode: off` in `models-config.yaml` to disable, or `on` to print a reminder if no
writable backend is available.

### 4. Strix Halo (`gfx1151`) Unified Memory Only

On Strix Halo APUs, configure `amdgpu.gttsize` / `ttm.pages_limit` (or your BIOS UMA carve-out) to expose the desired
unified GPU memory pool before starting large models. See
[compatibility.md#strix-halo-gfx1151-notes](compatibility.md#strix-halo-gfx1151-notes) for profile behavior.

## Shell Completion & Alias

*(Skip this step if you installed via the Arch AUR package, which already installs system-wide completions and the
`lha` alias.)*

```sh
llama-handler completion install --rc
```

This installs dynamic Bash, Zsh, or Fish tab-completion (with engine-filtered models and live sysfs hardware options)
and a collision-safe `lha` alias that yields automatically if another `lha` binary is on `$PATH`. Restart your shell
or source your rc file to activate it.

## First-Run Configuration & First Model

1. **Inspect detected hardware and host tuning:**
   ```sh
   llama-handler hardware
   ```
2. **Initialize your master config (`~/.config/llama-handler/models-config.yaml`) and desktop VRAM/RAM reserves:**
   ```sh
   llama-handler config init
   ```
3. **Discover already-cached Hugging Face models or download a new one:**
   ```sh
   llama-handler config scan
   # Download into the shared ~/.cache/huggingface/hub cache (requires `hf` login for gated repos):
   llama-handler models add owner/repo
   ```
   Edit `~/.config/llama-handler/models-config.yaml` to register any custom models (annotated skeleton:
   [`examples/models-config.yaml`](../examples/models-config.yaml)).
4. **Start an engine and load a model:**
   ```sh
   lha use llama-rocm qwen4-35b-a3b-gguf        # start llama-rocm & load model (stops sibling if idle)
   lha use radiance mistral-5-nano --parallel 4 # switch to Radiance (waits on TIME_WAIT, loads model)
   ```
5. **Inspect state or open the Web UI:**
   ```sh
   lha status
   lha open
   ```

## Optional: Caddy TLS Reverse Proxy

To expose a unified HTTPS endpoint (`https://<host>:8443/v1`) with Bearer authentication, blocked admin routes, and
fail-fast `503` responses on a shared `llama-paddock` network:

```sh
llama-handler reverse-proxy init --remote-host myhost.fritz.box
llama-handler reverse-proxy start
llama-handler reverse-proxy export-ca
```

Then add `network: llama-paddock` to `~/.config/llama-handler/models-config.yaml`. See
[reverse-proxy.md](reverse-proxy.md) for the complete reverse-proxy runbook and client CA onboarding.

## Verification Checklist

Run these quick checks to confirm your host is ready:

```sh
ulimit -l                           # unlimited (for Radiance pinned host pools)
llama-handler --version             # prints installed version & commit provenance
llama-handler hardware              # shows detected AMD GPU profile, memory & CPU scaling backend
llama-handler status                # shows container runtime, containers & active engine
llama-handler reverse-proxy verify  # (optional) strict TLS end-to-end check if Caddy proxy is enabled
```
