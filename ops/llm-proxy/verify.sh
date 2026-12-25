#!/usr/bin/env bash
# =============================================================================
# End-to-end TLS, routing, auth, admin-block, and fail-fast 503 verification
# for the llama-handler Caddy reverse proxy (strict CA verification always).
#
# Usage:
#   ./verify.sh [--env-file PATH] [--cacert PATH] [--test-recovery CONTAINER]
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
XDG_CFG="${XDG_CONFIG_HOME:-$HOME/.config}"
RUNTIME="${LLAMA_HANDLER_RUNTIME:-podman}"

ENV_FILE=""
CA_CERT=""
RECOVERY_TARGET=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-file)
            ENV_FILE="$2"
            shift 2
            ;;
        --cacert)
            CA_CERT="$2"
            shift 2
            ;;
        --test-recovery)
            RECOVERY_TARGET="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--env-file PATH] [--cacert PATH] [--test-recovery radiance|llama-rocm]"
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$ENV_FILE" ]]; then
    if [[ -r "$XDG_CFG/llama-handler/proxy.env" ]]; then
        ENV_FILE="$XDG_CFG/llama-handler/proxy.env"
    elif [[ -r "$SCRIPT_DIR/proxy.env" ]]; then
        ENV_FILE="$SCRIPT_DIR/proxy.env"
    else
        echo "error: no proxy.env found (pass --env-file or create $XDG_CFG/llama-handler/proxy.env)" >&2
        exit 1
    fi
fi

set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a

PROXY_REMOTE_HOST="${PROXY_REMOTE_HOST:?PROXY_REMOTE_HOST must be set in $ENV_FILE}"
PROXY_HTTPS_PORT="${PROXY_HTTPS_PORT:-8443}"
TLS_MODE="${TLS_MODE:-internal}"
LLM_PROXY_API_KEY="${LLM_PROXY_API_KEY:?LLM_PROXY_API_KEY must be set in $ENV_FILE}"

CURL_CA_ARGS=()
if [[ -n "$CA_CERT" ]]; then
    CURL_CA_ARGS=(--cacert "$CA_CERT")
elif [[ "$TLS_MODE" == "internal" ]]; then
    if [[ -r "$XDG_CFG/llama-handler/certs/caddy-root.crt" ]]; then
        CURL_CA_ARGS=(--cacert "$XDG_CFG/llama-handler/certs/caddy-root.crt")
    elif [[ -r "$SCRIPT_DIR/certs/caddy-root.crt" ]]; then
        CURL_CA_ARGS=(--cacert "$SCRIPT_DIR/certs/caddy-root.crt")
    fi
fi

BASE_LOCAL="https://localhost:${PROXY_HTTPS_PORT}"
BASE_REMOTE="https://${PROXY_REMOTE_HOST}:${PROXY_HTTPS_PORT}"

PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0

pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    echo "[PASS] $1"
}

fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    echo "[FAIL] $1" >&2
}

skip() {
    SKIP_COUNT=$((SKIP_COUNT + 1))
    echo "[SKIP] $1"
}

is_running() {
    local cname="$1"
    local st
    st="$("$RUNTIME" inspect -f '{{.State.Running}}' "$cname" 2>/dev/null || echo false)"
    [[ "$st" == "true" ]]
}

# Perform an HTTPS request and capture status code, elapsed ms, and body.
REQ_CODE=""
REQ_MS=""
REQ_BODY=""
do_request() {
    local url="$1"
    local auth_mode="${2:-auth}"
    local tmp_body
    tmp_body="$(mktemp)"

    local -a headers=()
    if [[ "$auth_mode" == "auth" ]]; then
        headers=(-H "Authorization: Bearer ${LLM_PROXY_API_KEY}")
    fi

    local meta
    if ! meta="$(curl -sS --max-time 10 "${CURL_CA_ARGS[@]}" "${headers[@]}" \
        -o "$tmp_body" -w '%{http_code} %{time_total}' "$url" 2>&1)"; then
        REQ_CODE="000"
        REQ_MS="99999"
        REQ_BODY="$meta"
        rm -f "$tmp_body"
        return 1
    fi

    REQ_CODE="${meta%% *}"
    local sec="${meta#* }"
    REQ_MS="$(awk -v s="$sec" 'BEGIN { printf "%d", s * 1000 }')"
    REQ_BODY="$(cat "$tmp_body")"
    rm -f "$tmp_body"
    return 0
}

echo "Verifying Caddy TLS proxy:"
echo "  local:  $BASE_LOCAL"
echo "  remote: $BASE_REMOTE"
if [[ ${#CURL_CA_ARGS[@]} -gt 0 ]]; then
    echo "  CA:     ${CURL_CA_ARGS[1]}"
else
    echo "  CA:     system trust store"
fi
echo ""

# 1. Unified active-engine endpoint (/v1/models) when any backend is running
if is_running "radiance" || is_running "llama-rocm"; then
    if do_request "${BASE_LOCAL}/v1/models" auth && [[ "$REQ_CODE" == "200" ]] && [[ "$REQ_BODY" == *'"data"'* ]]; then
        pass "GET ${BASE_LOCAL}/v1/models (unified active engine) -> 200 JSON (${REQ_MS}ms)"
    else
        fail "GET ${BASE_LOCAL}/v1/models -> expected 200 JSON, got HTTP ${REQ_CODE} (${REQ_BODY:0:200})"
    fi
fi

# 2. Radiance over localhost (TLS verified)
if is_running "radiance"; then
    if do_request "${BASE_LOCAL}/radiance/v1/models" auth && [[ "$REQ_CODE" == "200" ]] && [[ "$REQ_BODY" == *'"object":"list"'* ]]; then
        pass "GET ${BASE_LOCAL}/radiance/v1/models -> 200 JSON (${REQ_MS}ms)"
    else
        fail "GET ${BASE_LOCAL}/radiance/v1/models -> expected 200 JSON, got HTTP ${REQ_CODE} (${REQ_BODY:0:200})"
    fi

    # 2. Radiance over PROXY_REMOTE_HOST (TLS verified)
    if do_request "${BASE_REMOTE}/radiance/v1/models" auth && [[ "$REQ_CODE" == "200" ]] && [[ "$REQ_BODY" == *'"object":"list"'* ]]; then
        pass "GET ${BASE_REMOTE}/radiance/v1/models -> 200 JSON (TLS verified, ${REQ_MS}ms)"
    else
        fail "GET ${BASE_REMOTE}/radiance/v1/models -> expected 200 JSON, got HTTP ${REQ_CODE} (${REQ_BODY:0:200})"
    fi
else
    skip "radiance container is stopped; testing fail-fast 503 on /radiance/v1/models instead"
    if do_request "${BASE_LOCAL}/radiance/v1/models" auth \
        && [[ "$REQ_CODE" == "503" ]] \
        && [[ "$REQ_BODY" == *'"resource_unavailable"'* ]] \
        && [[ "$REQ_MS" -lt 3000 ]]; then
        pass "Stopped radiance -> HTTP 503 resource_unavailable in ${REQ_MS}ms (<3000ms)"
    else
        fail "Stopped radiance -> expected 503 resource_unavailable <3s, got HTTP ${REQ_CODE} in ${REQ_MS}ms (${REQ_BODY:0:200})"
    fi
fi

# 3. llama.cpp over localhost (200 if running, or fail-fast 503 if stopped)
if is_running "llama-rocm"; then
    if do_request "${BASE_LOCAL}/llamacpp/v1/models" auth && [[ "$REQ_CODE" == "200" ]] && [[ "$REQ_BODY" == *'"data"'* ]]; then
        pass "GET ${BASE_LOCAL}/llamacpp/v1/models -> 200 JSON (${REQ_MS}ms)"
    else
        fail "GET ${BASE_LOCAL}/llamacpp/v1/models -> expected 200 JSON, got HTTP ${REQ_CODE} (${REQ_BODY:0:200})"
    fi
else
    if do_request "${BASE_LOCAL}/llamacpp/v1/models" auth \
        && [[ "$REQ_CODE" == "503" ]] \
        && [[ "$REQ_BODY" == *'"resource_unavailable"'* ]] \
        && [[ "$REQ_MS" -lt 3000 ]]; then
        pass "Stopped llama-rocm -> HTTP 503 resource_unavailable in ${REQ_MS}ms (<3000ms)"
    else
        fail "Stopped llama-rocm -> expected 503 resource_unavailable <3s, got HTTP ${REQ_CODE} in ${REQ_MS}ms (${REQ_BODY:0:200})"
    fi
fi

# 4. Security: Admin routes blocked (403) on remote host (both unauth and auth)
if do_request "${BASE_REMOTE}/radiance/admin/fleet" noauth && [[ "$REQ_CODE" == "403" ]]; then
    pass "Unauthenticated GET ${BASE_REMOTE}/radiance/admin/fleet -> 403"
else
    fail "Unauthenticated GET ${BASE_REMOTE}/radiance/admin/fleet -> expected 403, got HTTP ${REQ_CODE}"
fi

if do_request "${BASE_REMOTE}/radiance/admin/fleet" auth && [[ "$REQ_CODE" == "403" ]]; then
    pass "Authenticated GET ${BASE_REMOTE}/radiance/admin/fleet -> 403"
else
    fail "Authenticated GET ${BASE_REMOTE}/radiance/admin/fleet -> expected 403, got HTTP ${REQ_CODE}"
fi

# 5. Security: Unauthenticated inference request rejected (401) + unknown path (404)
if do_request "${BASE_REMOTE}/radiance/v1/models" noauth && [[ "$REQ_CODE" == "401" ]]; then
    pass "Unauthenticated GET ${BASE_REMOTE}/radiance/v1/models -> 401"
else
    fail "Unauthenticated GET ${BASE_REMOTE}/radiance/v1/models -> expected 401, got HTTP ${REQ_CODE}"
fi

if do_request "${BASE_LOCAL}/nonexistent" auth && [[ "$REQ_CODE" == "404" ]]; then
    pass "Unknown path GET ${BASE_LOCAL}/nonexistent -> 404 JSON"
else
    fail "Unknown path GET ${BASE_LOCAL}/nonexistent -> expected 404, got HTTP ${REQ_CODE}"
fi

# 6. Optional live stop -> 503 -> restart -> 200 recovery test (without Caddy restart)
if [[ -n "$RECOVERY_TARGET" ]]; then
    route_prefix="/radiance"
    [[ "$RECOVERY_TARGET" == llama-* ]] && route_prefix="/llamacpp"

    echo ""
    echo "Running live recovery test on '$RECOVERY_TARGET' ($route_prefix/v1/models)..."
    was_running=false
    is_running "$RECOVERY_TARGET" && was_running=true

    if [[ "$was_running" == "true" ]]; then
        "$RUNTIME" stop "$RECOVERY_TARGET" >/dev/null
    fi

    if do_request "${BASE_LOCAL}${route_prefix}/v1/models" auth \
        && [[ "$REQ_CODE" == "503" ]] \
        && [[ "$REQ_BODY" == *'"resource_unavailable"'* ]] \
        && [[ "$REQ_MS" -lt 3000 ]]; then
        pass "Recovery stop: ${RECOVERY_TARGET} stopped -> 503 resource_unavailable in ${REQ_MS}ms"
    else
        fail "Recovery stop: expected 503 <3s, got HTTP ${REQ_CODE} in ${REQ_MS}ms"
    fi

    "$RUNTIME" start "$RECOVERY_TARGET" >/dev/null
    recovered=false
    for _ in $(seq 1 45); do
        if do_request "${BASE_LOCAL}${route_prefix}/v1/models" auth && [[ "$REQ_CODE" == "200" ]]; then
            recovered=true
            break
        fi
        sleep 1
    done

    if [[ "$recovered" == "true" ]]; then
        pass "Recovery start: ${RECOVERY_TARGET} recovered -> 200 automatically with no Caddy restart"
    else
        fail "Recovery start: ${RECOVERY_TARGET} did not return 200 within 45s (last HTTP ${REQ_CODE})"
    fi

    if [[ "$was_running" == "false" ]]; then
        "$RUNTIME" stop "$RECOVERY_TARGET" >/dev/null
    fi
fi

echo ""
echo "Summary: ${PASS_COUNT} passed, ${FAIL_COUNT} failed, ${SKIP_COUNT} skipped"
[[ "$FAIL_COUNT" -eq 0 ]]
