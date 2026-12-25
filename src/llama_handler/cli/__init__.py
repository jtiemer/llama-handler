"""CLI argument parser, command handlers, and generated capabilities overview."""

from __future__ import annotations

from llama_handler.cli.config_cmd import cmd_config
from llama_handler.cli.containers import (
    cmd_create,
    cmd_logs,
    cmd_remove,
    cmd_restart,
    cmd_start,
    cmd_stop,
    cmd_update,
    cmd_use,
)
from llama_handler.cli.hardware_cmd import (
    cmd_capabilities,
    cmd_hardware,
    cmd_help,
    cmd_open,
    cmd_status,
    cmd_version,
)
from llama_handler.cli.main import build_parser, main
from llama_handler.cli.metrics_cmd import cmd_metrics
from llama_handler.cli.models import (
    cmd_load,
    cmd_models,
    cmd_parallel,
    cmd_reload,
    cmd_unload,
)
from llama_handler.completion import cmd_completion
from llama_handler.reverse_proxy import cmd_reverse_proxy

__all__ = [
    "build_parser",
    "cmd_capabilities",
    "cmd_completion",
    "cmd_config",
    "cmd_create",
    "cmd_hardware",
    "cmd_help",
    "cmd_load",
    "cmd_logs",
    "cmd_metrics",
    "cmd_models",
    "cmd_open",
    "cmd_parallel",
    "cmd_reload",
    "cmd_remove",
    "cmd_restart",
    "cmd_reverse_proxy",
    "cmd_start",
    "cmd_status",
    "cmd_stop",
    "cmd_unload",
    "cmd_update",
    "cmd_use",
    "cmd_version",
    "main",
]
