#!/usr/bin/env bash
# =============================================================================
# Create the deterministic shared `llama-paddock` Podman network (dns_enabled: true)
# and audit backend loopback isolation for the Caddy TLS reverse proxy.
# =============================================================================
set -euo pipefail

NETWORK_NAME="${LLM_PROXY_NETWORK:-llama-paddock}"
RUNTIME="${LLAMA_HANDLER_RUNTIME:-podman}"

if ! command -v "$RUNTIME" >/dev/null 2>&1; then
    echo "error: container runtime '$RUNTIME' not found on PATH" >&2
    exit 1
fi

if "$RUNTIME" network exists "$NETWORK_NAME" 2>/dev/null; then
    echo "Network '$NETWORK_NAME' already exists."
else
    echo "Creating user-defined network '$NETWORK_NAME'..."
    "$RUNTIME" network create "$NETWORK_NAME" >/dev/null
fi

dns_enabled="$("$RUNTIME" network inspect "$NETWORK_NAME" --format '{{.DNSEnabled}}' 2>/dev/null || true)"
driver="$("$RUNTIME" network inspect "$NETWORK_NAME" --format '{{.Driver}}' 2>/dev/null || true)"
echo "Network '$NETWORK_NAME': driver=${driver:-unknown}, dns_enabled=${dns_enabled:-unknown}"

if [[ "$dns_enabled" != "true" ]]; then
    echo "error: expected dns_enabled=true on '$NETWORK_NAME' (got '${dns_enabled:-empty}')" >&2
    exit 1
fi

echo ""
echo "Host Podman mode & port audit:"
rootless="$("$RUNTIME" info --format '{{.Host.Security.Rootless}}' 2>/dev/null || echo unknown)"
unpriv_start="$(sysctl -n net.ipv4.ip_unprivileged_port_start 2>/dev/null || echo unknown)"
echo "  rootless:                           $rootless"
echo "  net.ipv4.ip_unprivileged_port_start: $unpriv_start"

if [[ "$rootless" == "true" && "$unpriv_start" =~ ^[0-9]+$ && "$unpriv_start" -gt 443 ]]; then
    echo "  note: use PROXY_HTTPS_PORT=8443, or lower ip_unprivileged_port_start=443 to bind :443."
fi

if command -v ss >/dev/null 2>&1; then
    echo ""
    echo "Checking raw backend ports (8000 / 8080) are not bound to 0.0.0.0 / [::]:"
    exposed="$(ss -tlnp 2>/dev/null | awk '$4 ~ /(^0\.0\.0\.0:|\*:|\[::\]:)(8000|8080)$/ {print}' || true)"
    if [[ -n "$exposed" ]]; then
        echo "WARNING: raw backend port appears bound on wildcard address:" >&2
        echo "$exposed" >&2
        echo "Recreate backend containers without --lan (e.g. llama-handler create <target> --replace --network $NETWORK_NAME)." >&2
        exit 2
    fi
    echo "  OK: ports 8000/8080 are not exposed on 0.0.0.0."
fi
