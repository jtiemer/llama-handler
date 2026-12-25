#!/usr/bin/env bash
# =============================================================================
# Export ONLY Caddy's public internal root CA certificate (never the private key)
# and build a combined user CA bundle so Node/Bun/Python/curl trust both Caddy
# and public internet CAs without requiring root privileges.
# =============================================================================
set -euo pipefail

RUNTIME="${LLAMA_HANDLER_RUNTIME:-podman}"
CONTAINER="${CADDY_CONTAINER_NAME:-caddy-llm}"
XDG_CFG="${XDG_CONFIG_HOME:-$HOME/.config}"
OUT_DIR="${CA_OUT_DIR:-$XDG_CFG/llama-handler/certs}"
CA_CRT="$OUT_DIR/caddy-root.crt"
COMBINED_BUNDLE="$OUT_DIR/ca-bundle.pem"
CADDY_CA_PATH="/data/caddy/pki/authorities/local/root.crt"

mkdir -p "$OUT_DIR"
chmod 755 "$OUT_DIR"

# Wait briefly for Caddy to initialize its local PKI on first boot.
for _ in $(seq 1 15); do
    if "$RUNTIME" exec "$CONTAINER" test -f "$CADDY_CA_PATH" 2>/dev/null; then
        break
    fi
    sleep 1
done

if ! "$RUNTIME" exec "$CONTAINER" test -f "$CADDY_CA_PATH" 2>/dev/null; then
    echo "error: '$CADDY_CA_PATH' not found in container '$CONTAINER' (is Caddy running with tls internal?)" >&2
    exit 1
fi

tmp_crt="$(mktemp "$OUT_DIR/.caddy-root.XXXXXX")"
trap 'rm -f "$tmp_crt"' EXIT

"$RUNTIME" cp "${CONTAINER}:${CADDY_CA_PATH}" "$tmp_crt"

if grep -q "PRIVATE KEY" "$tmp_crt"; then
    echo "error: refusing to export file containing private key material" >&2
    exit 1
fi

if command -v openssl >/dev/null 2>&1; then
    openssl x509 -in "$tmp_crt" -noout -subject -dates
fi

chmod 644 "$tmp_crt"
mv -f "$tmp_crt" "$CA_CRT"
echo "Exported public Caddy root CA: $CA_CRT"

# Build a combined system + Caddy CA bundle for SSL_CERT_FILE / CURL_CA_BUNDLE.
sys_bundle=""
for candidate in \
    /etc/ssl/certs/ca-certificates.crt \
    /etc/pki/tls/certs/ca-bundle.crt \
    /etc/ssl/ca-bundle.pem; do
    if [[ -r "$candidate" ]]; then
        sys_bundle="$candidate"
        break
    fi
done

if [[ -n "$sys_bundle" ]]; then
    tmp_bundle="$(mktemp "$OUT_DIR/.ca-bundle.XXXXXX")"
    {
        cat "$sys_bundle"
        printf '\n'
        cat "$CA_CRT"
    } >"$tmp_bundle"
    chmod 644 "$tmp_bundle"
    mv -f "$tmp_bundle" "$COMBINED_BUNDLE"
    echo "Built combined CA bundle:      $COMBINED_BUNDLE"
fi

cat <<EOF

Client trust options (no insecure -k flag needed):
  User-level (no sudo):
    export NODE_EXTRA_CA_CERTS="$CA_CRT"
    export SSL_CERT_FILE="$COMBINED_BUNDLE"
    export CURL_CA_BUNDLE="$COMBINED_BUNDLE"

  System-wide on Arch / Fedora / RHEL (optional):
    sudo cp "$CA_CRT" /etc/ca-certificates/trust-source/anchors/llama-handler-caddy-root.crt
    sudo update-ca-trust

  System-wide on Debian / Ubuntu (optional):
    sudo cp "$CA_CRT" /usr/local/share/ca-certificates/llama-handler-caddy-root.crt
    sudo update-ca-certificates
EOF
