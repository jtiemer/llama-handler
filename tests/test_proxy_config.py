"""Static validation tests for ops/llm-proxy Caddy TLS reverse proxy assets."""

from __future__ import annotations

from pathlib import Path

import yaml

PROXY_DIR = Path(__file__).resolve().parents[1] / "ops" / "llm-proxy"


def test_caddyfile_routes_auth_and_fail_fast_503():
    caddyfile = PROXY_DIR / "Caddyfile"
    assert caddyfile.is_file()
    text = caddyfile.read_text(encoding="utf-8")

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


def test_compose_yaml_pins_caddy_version_and_volumes():
    compose_path = PROXY_DIR / "compose.yaml"
    assert compose_path.is_file()
    doc = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    svc = doc["services"]["caddy-llm"]
    assert "2.11.9-alpine" in svc["image"]
    assert "llama-paddock" in svc["networks"]
    assert doc["networks"]["llama-paddock"]["external"] is True
    assert "caddy_data" in doc["volumes"]
    assert "caddy_config" in doc["volumes"]
    assert any("/etc/caddy/Caddyfile:ro" in v for v in svc["volumes"])


def test_export_ca_and_verify_scripts_enforce_strict_tls():
    export_ca = PROXY_DIR / "export-ca.sh"
    verify = PROXY_DIR / "verify.sh"
    assert export_ca.is_file()
    assert verify.is_file()

    export_text = export_ca.read_text(encoding="utf-8")
    assert "root.crt" in export_text
    assert "root.key" not in export_text
    assert "PRIVATE KEY" in export_text

    verify_text = verify.read_text(encoding="utf-8")
    # Never allow insecure TLS bypass in verification script
    assert " -k " not in verify_text
    assert "--insecure" not in verify_text
    assert "resource_unavailable" in verify_text
    assert "/radiance/admin/fleet" in verify_text


def test_quadlet_unit_and_runbook_exist():
    quadlet = PROXY_DIR / "caddy-llm.container"
    readme = PROXY_DIR / "README.md"
    assert quadlet.is_file()
    assert readme.is_file()

    q_text = quadlet.read_text(encoding="utf-8")
    assert "Image=docker.io/library/caddy:2.11.9-alpine" in q_text
    assert "Network=llama-paddock" in q_text
    assert "Volume=caddy_data:/data" in q_text
    assert "Volume=caddy_config:/config" in q_text
    assert "WantedBy=default.target" in q_text

    r_text = readme.read_text(encoding="utf-8")
    assert "verify.sh" in r_text
    assert "LLM_PROXY_API_KEY" in r_text
    assert "caddy-llm.service" in r_text
