"""Tests for the bundled `llama_handler.reverse_proxy` package and CLI (#133)."""

from __future__ import annotations

import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from llama_handler import cli
from llama_handler.reverse_proxy import (
    BUNDLED_ASSET_NAMES,
    DEFAULT_CADDY_VERSION,
    asset_text,
    export_ca,
    init_reverse_proxy,
    verify_reverse_proxy,
)
from llama_handler.reverse_proxy import core as rp_core

ROOT = Path(__file__).resolve().parents[1]


def test_bundled_caddyfile_routes_auth_and_fail_fast_503():
    text = asset_text("Caddyfile")

    # Core routing, streaming, auth, admin block, unified /v1/*, and 503 OpenAI error shape
    assert "handle /v1/*" in text
    assert "lb_policy first" in text
    assert "handle_path /radiance/*" in text
    assert "handle_path /llamacpp/*" in text
    assert "flush_interval -1" in text
    assert "dial_timeout 2s" in text
    assert "response_header_timeout 360s" in text
    assert "read_timeout 360s" in text
    assert "LLM_PROXY_API_KEY" in text
    assert "/radiance/admin/*" in text
    assert "/radiance/diagnostics*" in text or "/radiance/diagnostics/*" in text
    assert "resource_unavailable" in text
    assert "Retry-After 5" in text
    assert "502, 503, 504" in text


def test_bundled_compose_quadlet_and_docs():
    for name in BUNDLED_ASSET_NAMES:
        assert asset_text(name).strip(), f"bundled asset {name!r} should not be empty"

    doc = yaml.safe_load(asset_text("compose.yaml"))
    svc = doc["services"]["caddy-llm"]
    assert DEFAULT_CADDY_VERSION in svc["image"]
    assert "llama-paddock" in svc["networks"]
    assert doc["networks"]["llama-paddock"]["external"] is True
    assert "caddy_data" in doc["volumes"]
    assert "caddy_config" in doc["volumes"]
    assert "caddy_data:/data" in svc["volumes"]
    assert "caddy_config:/config" in svc["volumes"]
    assert any("/etc/caddy/Caddyfile:ro" in v for v in svc["volumes"])

    q_text = asset_text("caddy-llm.container")
    assert f"Image=docker.io/library/caddy:{DEFAULT_CADDY_VERSION}" in q_text
    assert "Network=llama-paddock" in q_text
    assert "Volume=caddy_data:/data" in q_text
    assert "Volume=caddy_config:/config" in q_text
    assert "WantedBy=default.target" in q_text

    doc_md = (ROOT / "docs" / "reverse-proxy.md").read_text(encoding="utf-8")
    assert "llama-handler reverse-proxy" in doc_md
    assert "LLM_PROXY_API_KEY" in doc_md
    assert "caddy-llm.service" in doc_md


def test_reverse_proxy_core_enforces_strict_tls_and_public_ca_only():
    core_src = (ROOT / "src" / "llama_handler" / "reverse_proxy" / "core.py").read_text(encoding="utf-8")
    assert "CERT_NONE" not in core_src
    assert "check_hostname = False" not in core_src
    assert "root.key" not in core_src
    assert "PRIVATE KEY" in core_src


def test_init_reverse_proxy_writes_files_with_strict_modes_and_is_idempotent(tmp_path: Path):
    res = init_reverse_proxy(
        remote_host="pica.fritz.box",
        https_port=8443,
        tls_mode="internal",
        network="llama-paddock",
        install_quadlet=True,
        home=tmp_path,
        runtime="podman",
        ensure_net=False,
    )
    caddyfile = Path(res["caddyfile"])
    env_file = Path(res["env_file"])
    client_sh = Path(res["client_env_script"])
    quadlet = Path(res["quadlet"])

    assert caddyfile.is_file()
    assert env_file.is_file()
    assert client_sh.is_file()
    assert quadlet.is_file()
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(client_sh.stat().st_mode) == 0o600
    assert stat.S_IMODE(caddyfile.stat().st_mode) == 0o644
    assert stat.S_IMODE(quadlet.stat().st_mode) == 0o644

    env_map = rp_core.parse_env_file(env_file)
    assert env_map["PROXY_REMOTE_HOST"] == "pica.fritz.box"
    assert env_map["PROXY_HTTPS_PORT"] == "8443"
    assert len(env_map["LLM_PROXY_API_KEY"]) == 64
    assert len(env_map["RADIANCE_API_KEY"]) == 64

    # Re-running without --force must not overwrite existing secrets
    orig_key = env_map["LLM_PROXY_API_KEY"]
    res2 = init_reverse_proxy(
        remote_host="other.host",
        home=tmp_path,
        runtime="podman",
        ensure_net=False,
    )
    assert res2["wrote"] == []
    assert rp_core.parse_env_file(env_file)["LLM_PROXY_API_KEY"] == orig_key


def test_export_ca_writes_bundle_and_rejects_private_key(tmp_path: Path, monkeypatch):
    fake_sys_ca = tmp_path / "sys-ca.crt"
    fake_sys_ca.write_text("-----BEGIN CERTIFICATE-----\nSYS\n-----END CERTIFICATE-----\n", encoding="utf-8")

    cert_payload = "-----BEGIN CERTIFICATE-----\nCADDYROOT\n-----END CERTIFICATE-----\n"

    def fake_run_cmd(cmd, *, capture=False, check=True):
        if cmd[1] == "exec":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if cmd[1] == "cp":
            Path(cmd[3]).write_text(cert_payload, encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(rp_core, "run_cmd", fake_run_cmd)
    out_dir = tmp_path / "certs"
    res = export_ca(
        out_dir=out_dir,
        runtime="podman",
        system_ca_candidates=(fake_sys_ca,),
        wait_seconds=1,
    )
    ca_cert = Path(res["ca_cert"])
    ca_bundle = Path(res["ca_bundle"])
    assert ca_cert.read_text(encoding="utf-8") == cert_payload
    assert "SYS" in ca_bundle.read_text(encoding="utf-8")
    assert "CADDYROOT" in ca_bundle.read_text(encoding="utf-8")

    # Refuse any payload containing private key material
    cert_payload = "-----BEGIN EC " + "PRIVATE KEY-----\nSECRET\n-----END EC " + "PRIVATE KEY-----\n"
    with pytest.raises(SystemExit):
        export_ca(
            out_dir=tmp_path / "certs_bad",
            runtime="podman",
            system_ca_candidates=(fake_sys_ca,),
            wait_seconds=1,
        )


def test_verify_reverse_proxy_evaluates_all_routes_and_json_cli(tmp_path: Path, monkeypatch, capsys):
    env_file = tmp_path / "proxy.env"
    env_file.write_text(
        "PROXY_REMOTE_HOST=pica.fritz.box\n"
        "PROXY_HTTPS_PORT=8443\n"
        "TLS_MODE=acme\n"
        "LLM_PROXY_API_KEY=test-secret-token\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(rp_core, "_is_container_running", lambda name, rt: name == "radiance")

    def fake_https_get(url: str, *, api_key: str | None, ssl_ctx, timeout: float = 10.0):
        if "/radiance/admin/" in url:
            return 403, '{"error":{"code":"admin_forbidden"}}', 4
        if api_key is None:
            return 401, '{"error":{"code":"invalid_api_key"}}', 3
        if url.endswith("/v1/models") and "/llamacpp/" in url:
            return 503, '{"error":{"code":"resource_unavailable"}}', 8
        if url.endswith("/v1/models"):
            return 200, '{"object":"list","data":[{"id":"mistral-5-nano"}]}', 12
        return 404, '{"error":{"code":"not_found"}}', 2

    monkeypatch.setattr(rp_core, "_https_get", fake_https_get)

    report = verify_reverse_proxy(env_file=env_file, runtime="podman")
    assert report.ok is True
    assert report.failed == 0
    assert report.passed == 8

    # Also check CLI `--json` output path
    monkeypatch.setattr(rp_core, "get_runtime", lambda: "podman")
    cli.main(["reverse-proxy", "verify", "--env-file", str(env_file), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["summary"]["passed"] == 8
