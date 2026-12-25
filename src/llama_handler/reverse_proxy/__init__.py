"""First-class Caddy TLS reverse proxy package for `llama-handler`."""

from __future__ import annotations

from llama_handler.reverse_proxy.cli import cmd_reverse_proxy
from llama_handler.reverse_proxy.core import (
    BUNDLED_ASSET_NAMES,
    DEFAULT_CADDY_IMAGE,
    DEFAULT_CADDY_VERSION,
    DEFAULT_HTTPS_PORT,
    DEFAULT_PROXY_CONTAINER,
    DEFAULT_PROXY_NETWORK,
    DEFAULT_PROXY_SERVICE,
    VerifyCheck,
    VerifyReport,
    asset_text,
    ensure_proxy_network,
    export_ca,
    init_reverse_proxy,
    parse_env_file,
    restart_reverse_proxy,
    start_reverse_proxy,
    status_reverse_proxy,
    stop_reverse_proxy,
    validate_caddyfile,
    verify_reverse_proxy,
)

__all__ = [
    "BUNDLED_ASSET_NAMES",
    "DEFAULT_CADDY_IMAGE",
    "DEFAULT_CADDY_VERSION",
    "DEFAULT_HTTPS_PORT",
    "DEFAULT_PROXY_CONTAINER",
    "DEFAULT_PROXY_NETWORK",
    "DEFAULT_PROXY_SERVICE",
    "VerifyCheck",
    "VerifyReport",
    "asset_text",
    "cmd_reverse_proxy",
    "ensure_proxy_network",
    "export_ca",
    "init_reverse_proxy",
    "parse_env_file",
    "restart_reverse_proxy",
    "start_reverse_proxy",
    "status_reverse_proxy",
    "stop_reverse_proxy",
    "validate_caddyfile",
    "verify_reverse_proxy",
]
