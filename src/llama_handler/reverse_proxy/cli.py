"""CLI handler for `llama-handler reverse-proxy` subcommands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from llama_handler.common import die
from llama_handler.reverse_proxy.core import (
    DEFAULT_HTTPS_PORT,
    DEFAULT_PROXY_NETWORK,
    export_ca,
    init_reverse_proxy,
    restart_reverse_proxy,
    start_reverse_proxy,
    status_reverse_proxy,
    stop_reverse_proxy,
    validate_caddyfile,
    verify_reverse_proxy,
)


def cmd_reverse_proxy(args: argparse.Namespace) -> None:
    action = getattr(args, "reverse_proxy_action", None)
    if not action:
        from llama_handler.cli.main import build_parser

        sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
        print(sub._name_parser_map["reverse-proxy"].format_help(), end="")
        return

    if action == "init":
        res = init_reverse_proxy(
            remote_host=getattr(args, "remote_host", None),
            https_port=int(getattr(args, "https_port", DEFAULT_HTTPS_PORT)),
            tls_mode=str(getattr(args, "tls_mode", "internal")),
            network=str(getattr(args, "network", None) or DEFAULT_PROXY_NETWORK),
            force=bool(getattr(args, "force", False)),
            install_quadlet=not bool(getattr(args, "no_quadlet", False)),
        )
        print(f"Reverse-proxy network: {res['network'].get('network')} ({res['runtime']})")
        print(f"Caddyfile:             {res['caddyfile']}")
        print(f"Env file (0600):       {res['env_file']}")
        print(f"Client env helper:     {res['client_env_script']}")
        if res["quadlet"]:
            print(f"Podman Quadlet:        {res['quadlet']}")
        if res["wrote"]:
            print(f"Written ({len(res['wrote'])}): {', '.join(res['wrote'])}")
        else:
            print("All reverse-proxy files already exist (pass --force to overwrite).")
        return

    if action == "start":
        mode = start_reverse_proxy(network=str(getattr(args, "network", None) or DEFAULT_PROXY_NETWORK))
        print(f"Started Caddy reverse proxy ({mode}).")
        return

    if action == "stop":
        mode = stop_reverse_proxy()
        print(f"Stopped Caddy reverse proxy ({mode}).")
        return

    if action == "restart":
        mode = restart_reverse_proxy(network=str(getattr(args, "network", None) or DEFAULT_PROXY_NETWORK))
        print(f"Restarted Caddy reverse proxy ({mode}).")
        return

    if action == "status":
        st = status_reverse_proxy()
        if getattr(args, "json", False):
            print(json.dumps(st, indent=2))
            return
        print(f"Reverse proxy ({st['runtime']}): container={st['container']} ({st['container_state']})")
        if st["systemd_service"]:
            print(f"  systemd unit:  {st['systemd_service']} ({st['systemd_state']})")
        print(f"  networks:      {', '.join(st['networks']) or '-'}")
        print(f"  local URL:     {st['local_v1_url']}")
        if st["remote_v1_url"]:
            print(f"  remote URL:    {st['remote_v1_url']}")
        print(f"  TLS mode:      {st['tls_mode']}")
        print(f"  CA cert:       {st['ca_cert'] or 'not exported yet (run `reverse-proxy export-ca`)'}")
        return

    if action == "export-ca":
        out_arg = getattr(args, "out", None)
        res = export_ca(out_dir=Path(out_arg) if out_arg else None)
        print(f"Exported public Caddy root CA: {res['ca_cert']}")
        if res["ca_bundle"]:
            print(f"Built combined CA bundle:      {res['ca_bundle']}")
        print("\nClient trust options (no insecure TLS bypass needed):")
        print(f'  export NODE_EXTRA_CA_CERTS="{res["ca_cert"]}"')
        if res["ca_bundle"]:
            print(f'  export SSL_CERT_FILE="{res["ca_bundle"]}"')
            print(f'  export CURL_CA_BUNDLE="{res["ca_bundle"]}"')
        return

    if action == "validate":
        cfg_arg = getattr(args, "caddyfile", None)
        ok, output = validate_caddyfile(Path(cfg_arg) if cfg_arg else None)
        if ok:
            print("Valid Caddyfile configuration.")
            return
        if output:
            print(output, file=sys.stderr)
        die("Caddyfile validation failed")

    if action == "verify":
        env_arg = getattr(args, "env_file", None)
        ca_arg = getattr(args, "cacert", None)
        report = verify_reverse_proxy(
            env_file=Path(env_arg) if env_arg else None,
            cacert=Path(ca_arg) if ca_arg else None,
            test_recovery=getattr(args, "test_recovery", None),
        )
        if getattr(args, "json", False):
            print(json.dumps(report.as_dict(), indent=2))
            if not report.ok:
                sys.exit(1)
            return
        print("Verifying Caddy TLS reverse proxy:")
        print(f"  local:  {report.local_base}")
        print(f"  remote: {report.remote_base}")
        print(f"  CA:     {report.ca_cert or 'system trust store'}\n")
        for chk in report.checks:
            tag = chk.status.upper()
            ms_str = f" ({chk.elapsed_ms}ms)" if chk.elapsed_ms is not None else ""
            stream = sys.stderr if chk.status == "fail" else sys.stdout
            print(f"[{tag}] {chk.detail}{ms_str}", file=stream)
        print(f"\nSummary: {report.passed} passed, {report.failed} failed, {report.skipped} skipped")
        if not report.ok:
            sys.exit(1)
        return

    die(f"unknown reverse-proxy action: {action}")
