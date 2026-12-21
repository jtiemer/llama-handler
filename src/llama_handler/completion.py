"""Fast dynamic shell tab-completion (Bash, Zsh, Fish) and guarded `lha` alias setup.

Designed to stay lightweight (<50 ms) by avoiding heavy optional imports
(`pyarrow`, `jinja2`, network calls, or GPU initialization).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from llama_handler.common import (
    ALL_TARGET_CHOICES,
    DEFAULT_CONFIG_PATH,
    TARGET_ALIASES,
    die,
)
from llama_handler.hardware import available_hardware_profiles, probe_local_devices

TOP_LEVEL_COMMANDS: tuple[str, ...] = (
    "use",
    "create",
    "start",
    "stop",
    "restart",
    "update",
    "remove",
    "rm",
    "logs",
    "open",
    "models",
    "load",
    "unload",
    "reload",
    "parallel",
    "status",
    "hardware",
    "capabilities",
    "metrics",
    "config",
    "completion",
)

GLOBAL_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--host",
        "--port",
        "--hf-cache",
        "--preset-file",
        "--config",
        "--hardware-profile",
        "--runtime",
    }
)

SUBCOMMAND_VALUE_FLAGS: frozenset[str] = frozenset(
    {
        "--parallel",
        "-P",
        "--models-max",
        "--memory-margin",
        "--max-ram-gb",
        "--restart",
        "--gpu",
        "--device",
        "--seccomp",
        "--extra",
        "--health-timeout",
        "--tail",
        "--out",
        "--image",
        "--include",
        "--revision",
        "--timeout",
        "--min-vram-gb",
        "--min-ram-free-gb",
        "--max-llm-ram-gb",
        "--engine",
        "--shell",
    }
)

ALL_VALUE_FLAGS: frozenset[str] = GLOBAL_VALUE_FLAGS | SUBCOMMAND_VALUE_FLAGS

GLOBAL_FLAGS: tuple[str, ...] = (
    "--host",
    "--port",
    "--hf-cache",
    "--preset-file",
    "--config",
    "--hardware-profile",
    "--runtime",
    "--version",
    "--help",
)

SUBCOMMAND_FLAGS: dict[str, tuple[str, ...]] = {
    "use": (
        "--replace",
        "--parallel",
        "--gpu",
        "--device",
        "--lan",
        "--restart",
        "--dry-run",
        "--force",
        "--force-render",
        "--download-missing",
        "--no-download",
        "--health-timeout",
    ),
    "create": (
        "--replace",
        "--parallel",
        "--gpu",
        "--device",
        "--lan",
        "--restart",
        "--dry-run",
        "--force",
        "--force-render",
        "--models-max",
        "--memory-margin",
        "--max-ram-gb",
        "--seccomp",
        "--no-webui",
        "--extra",
        "--download-missing",
        "--no-download",
        "--health-timeout",
    ),
    "start": (
        "--no-create",
        "--parallel",
        "--gpu",
        "--device",
        "--dry-run",
        "--force",
        "--force-render",
        "--download-missing",
        "--no-download",
        "--health-timeout",
    ),
    "stop": ("--force",),
    "restart": ("--force", "--dry-run", "--health-timeout"),
    "update": (
        "--image",
        "--start",
        "--no-start",
        "--reset-args",
        "--dry-run",
        "--force",
        "--gpu",
        "--device",
        "--parallel",
        "--health-timeout",
    ),
    "logs": ("--tail", "--follow", "-f"),
    "open": ("--print",),
    "status": ("--json",),
    "hardware": ("--json",),
    "capabilities": ("--json",),
    "metrics": ("--out", "--full", "--json"),
    "models": ("--reload", "--scan", "--json", "--include", "--revision"),
    "load": ("--no-wait", "--timeout", "--download-missing", "--no-download"),
    "unload": ("--park", "--no-wait", "--timeout"),
    "reload": ("--no-wait", "--timeout", "--force-render"),
    "config": ("--json", "--force", "--engine", "--parallel", "--lan", "--download-missing"),
    "completion": ("--shell",),
}

_ENGINE_FIRST_COMMANDS: frozenset[str] = frozenset(
    {"use", "switch", "create", "start", "stop", "restart", "update", "remove", "rm", "logs", "metrics"}
)
_ENGINE_MODEL_COMMANDS: frozenset[str] = frozenset({"use", "switch", "create", "start", "restart"})
_MODEL_FIRST_COMMANDS: frozenset[str] = frozenset({"load", "unload", "reload"})


def load_models_for_engine(
    config_path: Path,
    engine_target: str | None = None,
) -> list[str]:
    """Read `models-config.yaml` and return model identifiers compatible with `engine_target`."""
    path = config_path.expanduser()
    if not path.is_file():
        return []
    try:
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    models = raw.get("models")
    if not isinstance(models, dict):
        return []

    canonical = TARGET_ALIASES.get(engine_target) if engine_target else None
    results: list[str] = []
    seen: set[str] = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        s = str(val).strip()
        if s and s not in seen:
            seen.add(s)
            results.append(s)

    for key, entry in models.items():
        if not isinstance(entry, dict) or entry.get("enabled", True) is False:
            continue
        engines = [str(e) for e in (entry.get("engines") or [])]

        if canonical is not None:
            if canonical == "radiance":
                rad_block = entry.get("radiance")
                if not isinstance(rad_block, dict):
                    continue
                if engines and "radiance" not in engines:
                    continue
                _add(rad_block.get("id") or key)
                if rad_block.get("id") and str(rad_block["id"]) != str(key):
                    _add(key)
            else:
                llama_block = entry.get("llama")
                if not isinstance(llama_block, dict):
                    continue
                if engines and canonical not in engines:
                    continue
                _add(key)
                _add(llama_block.get("preset_name") or llama_block.get("hf-repo"))
        else:
            _add(key)
            rad_block = entry.get("radiance")
            if isinstance(rad_block, dict) and rad_block.get("id"):
                _add(rad_block["id"])
            llama_block = entry.get("llama")
            if isinstance(llama_block, dict):
                _add(llama_block.get("preset_name") or llama_block.get("hf-repo"))

    return results


def _extract_config_path(words: list[str]) -> Path:
    for i, w in enumerate(words):
        if w == "--config" and i + 1 < len(words):
            return Path(words[i + 1]).expanduser()
        if w.startswith("--config="):
            return Path(w.split("=", 1)[1]).expanduser()
    return Path(DEFAULT_CONFIG_PATH).expanduser()


def _extract_positionals(words: list[str], upto: int) -> list[str]:
    """Extract positional tokens before index `upto`, skipping flags and their value args."""
    positionals: list[str] = []
    i = 1
    while i < upto and i < len(words):
        tok = words[i]
        if tok == "--":
            positionals.extend(words[i + 1 : upto])
            break
        if tok.startswith("-"):
            if "=" not in tok and tok in ALL_VALUE_FLAGS:
                i += 2
                continue
            i += 1
            continue
        positionals.append(tok)
        i += 1
    return positionals


def complete_words(
    words: list[str],
    cword: int,
    *,
    config_path: Path | None = None,
    kfd_root: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    drm_root: Path = Path("/sys/class/drm"),
    meminfo: Path = Path("/proc/meminfo"),
) -> list[str]:
    """Compute context-aware completion candidates for `words[cword]`."""
    if not words:
        words = ["llama-handler", ""]
        cword = 1
    cword = max(1, min(cword, len(words)))
    cur = words[cword] if cword < len(words) else ""
    prev = words[cword - 1] if cword > 0 and cword - 1 < len(words) else ""
    cfg_path = config_path if config_path is not None else _extract_config_path(words)

    def _filter(cands: list[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for c in cands:
            if c.startswith(cur) and c not in seen:
                seen.add(c)
                out.append(c)
        return out

    # 1. Option value completion (context-free, works before or after subcommand).
    if prev in {"--gpu", "--device"}:
        devs = probe_local_devices(kfd_root=kfd_root, drm_root=drm_root)
        return _filter([d.selector for d in devs])
    if prev == "--hardware-profile":
        return _filter(available_hardware_profiles(kfd_root=kfd_root, drm_root=drm_root, meminfo=meminfo))
    if prev == "--runtime":
        return _filter(["auto", "podman", "docker"])
    if prev == "--seccomp":
        return _filter(["unconfined", "bundled"])
    if prev == "--restart":
        return _filter(["always", "on-failure", "no", "unless-stopped"])
    if prev == "--engine":
        return _filter(["all", "llama", "radiance"])
    if prev == "--shell":
        return _filter(["auto", "bash", "zsh", "fish"])

    positionals = _extract_positionals(words, cword)
    subcmd = positionals[0] if positionals else None

    # 2. Flag name completion when current word starts with `-`.
    if cur.startswith("-"):
        sub_flags = list(SUBCOMMAND_FLAGS.get(subcmd or "", ()))
        return _filter([*sub_flags, *GLOBAL_FLAGS])

    # 3. Top-level command completion.
    if not positionals or subcmd is None:
        return _filter(list(TOP_LEVEL_COMMANDS))

    # 4. Nested subcommands.
    if subcmd == "config" and len(positionals) == 1:
        return _filter(["init", "memory", "render", "import-webui", "scan", "show"])
    if subcmd == "completion" and len(positionals) == 1:
        return _filter(["bash", "zsh", "fish", "install"])
    if subcmd in {"models", "list", "ls"} and len(positionals) == 1:
        return _filter(["add"])
    if subcmd in {"capabilities", "caps", "help-all"} and len(positionals) == 1:
        return _filter(list(TOP_LEVEL_COMMANDS))

    # 5. Engine completion at positional 1.
    if subcmd in _ENGINE_FIRST_COMMANDS and len(positionals) == 1:
        return _filter(list(ALL_TARGET_CHOICES))

    # 6. Engine-filtered model completion at positional 2 (`use <engine> <model>`, etc.).
    if subcmd in _ENGINE_MODEL_COMMANDS and len(positionals) == 2:
        engine_arg = positionals[1]
        if engine_arg in TARGET_ALIASES:
            return _filter(load_models_for_engine(cfg_path, engine_arg))
        return []

    # 7. Model completion for `load`/`unload`/`reload` (pos 1) and `parallel <N> <model>` (pos 2).
    if (subcmd in _MODEL_FIRST_COMMANDS and len(positionals) == 1) or (
        subcmd == "parallel" and len(positionals) == 2
    ):
        return _filter(load_models_for_engine(cfg_path, None))

    return []


def run_fast_complete(argv: list[str]) -> int:
    """Internal `_complete` entrypoint invoked directly by Bash/Zsh/Fish completion scripts."""
    cword = 1
    words: list[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--cword" and i + 1 < len(argv):
            try:
                cword = int(argv[i + 1])
            except ValueError:
                cword = 1
            i += 2
        elif tok == "--shell" and i + 1 < len(argv):
            i += 2
        elif tok == "--":
            words = argv[i + 1 :]
            break
        else:
            words.append(tok)
            i += 1

    for cand in complete_words(words, cword):
        print(cand)
    return 0


def render_completion_script(shell: str) -> str:
    """Return the shell completion script (including collision-safe `lha` alias) for `shell`."""
    sh = shell.strip().lower()
    if sh == "bash":
        return (
            "# llama-handler Bash completion (generated by `llama-handler completion bash`)\n"
            "# Collision-safe `lha` alias (skips if `/usr/bin/lha` or another `lha` is installed).\n"
            "command -v lha >/dev/null 2>&1 || alias lha='llama-handler'\n\n"
            "_llama_handler_completions() {\n"
            "    local IFS=$'\\n'\n"
            "    local -a replies\n"
            '    mapfile -t replies < <(llama-handler _complete --shell bash --cword "$COMP_CWORD" '
            '-- "${COMP_WORDS[@]}" 2>/dev/null)\n'
            '    COMPREPLY=("${replies[@]}")\n'
            "}\n"
            "complete -o default -F _llama_handler_completions llama-handler\n"
            "complete -o default -F _llama_handler_completions lha\n"
        )
    if sh == "zsh":
        return (
            "#compdef llama-handler lha\n"
            "# llama-handler Zsh completion (generated by `llama-handler completion zsh`)\n"
            "# Collision-safe `lha` alias (skips if `/usr/bin/lha` or another `lha` is installed).\n"
            "command -v lha >/dev/null 2>&1 || alias lha='llama-handler'\n\n"
            "_llama_handler() {\n"
            "    local -a replies\n"
            "    local cword=$((CURRENT - 1))\n"
            '    replies=("${(@f)$(llama-handler _complete --shell zsh --cword "$cword" '
            '-- "${words[@]}" 2>/dev/null)}")\n'
            "    if (( ${#replies} )); then\n"
            "        compadd -a replies\n"
            "    else\n"
            "        _files\n"
            "    fi\n"
            "}\n"
            "compdef _llama_handler llama-handler lha\n"
        )
    if sh == "fish":
        return (
            "# llama-handler Fish completion (generated by `llama-handler completion fish`)\n"
            "# Collision-safe `lha` alias (skips if `/usr/bin/lha` or another `lha` is installed).\n"
            "if not type -q lha\n"
            "    alias lha llama-handler\n"
            "end\n\n"
            "function __llama_handler_complete\n"
            "    set -l tokens (commandline -opc)\n"
            "    set -l current (commandline -ct)\n"
            "    set -l cword (count $tokens)\n"
            "    llama-handler _complete --shell fish --cword $cword -- $tokens $current 2>/dev/null\n"
            "end\n"
            "complete -c llama-handler -f -a '(__llama_handler_complete)'\n"
            "complete -c lha -f -a '(__llama_handler_complete)'\n"
        )
    die(f"unsupported shell '{shell}' (expected: bash, zsh, fish)")


def detect_user_shell() -> str:
    """Detect user's login shell from `$SHELL`, defaulting to `bash`."""
    raw = os.environ.get("SHELL", "")
    name = Path(raw).name.lower() if raw else ""
    if name in {"bash", "zsh", "fish"}:
        return name
    return "bash"


def install_completion(shell: str, *, home: Path | None = None) -> tuple[str, Path, str]:
    """Install user-local completion script for `shell` and return `(shell, dest_path, activation_hint)`."""
    eff_shell = detect_user_shell() if shell == "auto" else shell.strip().lower()
    if eff_shell not in {"bash", "zsh", "fish"}:
        die(f"unsupported shell '{eff_shell}' (expected: auto, bash, zsh, fish)")

    base_home = home if home is not None else Path.home()
    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (base_home / ".local" / "share"))
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME") or (base_home / ".config"))

    if eff_shell == "bash":
        dest = xdg_data / "bash-completion" / "completions" / "llama-handler"
        hint = f'source "{dest}"  # or open a new shell (bash-completion auto-loads it)'
    elif eff_shell == "zsh":
        dest = xdg_data / "zsh" / "site-functions" / "_llama-handler"
        hint = f'fpath=("{dest.parent}" $fpath) && autoload -Uz compinit && compinit'
    else:
        dest = xdg_config / "fish" / "completions" / "llama-handler.fish"
        hint = "Fish loads completions automatically in new shells."

    script = render_completion_script(eff_shell)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(script, encoding="utf-8")
    return eff_shell, dest, hint


def cmd_completion(args: argparse.Namespace) -> None:
    action = args.completion_action
    if action == "install":
        sh, dest, hint = install_completion(getattr(args, "shell", "auto"))
        print(f"Installed {sh} completion (with guarded `lha` alias) to: {dest}")
        print(f"Activate: {hint}")
        return
    print(render_completion_script(action), end="")
