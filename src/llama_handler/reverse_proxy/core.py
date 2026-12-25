"""Core logic for the bundled Caddy TLS reverse proxy (`llama-handler reverse-proxy`)."""

from __future__ import annotations

import importlib.resources
import json
import os
import secrets
import shutil
import socket
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_handler.common import die, run_cmd
from llama_handler.container import container_exists, container_info, get_runtime

DEFAULT_CADDY_VERSION = "2.11.9-alpine"
DEFAULT_CADDY_IMAGE = f"docker.io/library/caddy:{DEFAULT_CADDY_VERSION}"
DEFAULT_PROXY_NETWORK = "llama-paddock"
DEFAULT_PROXY_CONTAINER = "caddy-llm"
DEFAULT_PROXY_SERVICE = "caddy-llm.service"
DEFAULT_HTTPS_PORT = 8443
CADDY_INTERNAL_CA_PATH = "/data/caddy/pki/authorities/local/root.crt"

BUNDLED_ASSET_NAMES: tuple[str, ...] = (
    "Caddyfile",
    "caddy-llm.container",
    "compose.yaml",
    "proxy.env.example",
)

_SYSTEM_CA_CANDIDATES: tuple[Path, ...] = (
    Path("/etc/ssl/certs/ca-certificates.crt"),
    Path("/etc/pki/tls/certs/ca-bundle.crt"),
    Path("/etc/ssl/ca-bundle.pem"),
)


def asset_text(name: str) -> str:
    """Return the UTF-8 contents of a bundled reverse-proxy asset."""
    return (
        importlib.resources.files("llama_handler.reverse_proxy.assets")
        .joinpath(name)
        .read_text(encoding="utf-8")
    )


def default_proxy_dir(*, home: Path | None = None) -> Path:
    if home is not None:
        return home / ".config" / "llama-handler"
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return xdg / "llama-handler"


def default_quadlet_path(*, home: Path | None = None) -> Path:
    if home is not None:
        return home / ".config" / "containers" / "systemd" / "caddy-llm.container"
    xdg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return xdg / "containers" / "systemd" / "caddy-llm.container"


def default_certs_dir(*, home: Path | None = None) -> Path:
    return default_proxy_dir(home=home) / "certs"


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a simple `KEY=VALUE` env file (ignoring comments and blank lines)."""
    out: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        out[key.strip()] = val
    return out


def _detect_remote_host() -> str:
    fqdn = socket.getfqdn().strip()
    if fqdn and fqdn not in {"localhost", "localhost.localdomain"}:
        return fqdn
    hn = socket.gethostname().strip()
    if hn and hn not in {"localhost", "localhost.localdomain"}:
        return hn
    return "llm.internal"


def _has_quadlet_systemd(quadlet_path: Path, runtime: str) -> bool:
    return runtime == "podman" and quadlet_path.is_file() and shutil.which("systemctl") is not None


def _systemctl_user(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return run_cmd(["systemctl", "--user", *args], capture=True, check=check)


def _write_file_mode(path: Path, content: str, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def ensure_proxy_network(
    network: str = DEFAULT_PROXY_NETWORK,
    *,
    runtime: str | None = None,
) -> dict[str, Any]:
    """Idempotently create the shared reverse-proxy container network and inspect DNS/port state."""
    rt = runtime or get_runtime()
    created = False
    exists_cmd = [rt, "network", "exists", network] if rt == "podman" else [rt, "network", "inspect", network]
    exists_res = run_cmd(exists_cmd, capture=True, check=False)
    if exists_res.returncode != 0:
        run_cmd([rt, "network", "create", network], capture=True, check=True)
        created = True

    driver = "bridge"
    dns_enabled: bool | None = None
    insp = run_cmd([rt, "network", "inspect", network], capture=True, check=False)
    if insp.returncode == 0 and insp.stdout.strip():
        try:
            parsed = json.loads(insp.stdout)
            entry = parsed[0] if isinstance(parsed, list) and parsed else parsed
            if isinstance(entry, dict):
                driver = str(entry.get("driver") or entry.get("Driver") or "bridge")
                raw_dns = entry.get("dns_enabled")
                if raw_dns is None:
                    raw_dns = entry.get("DNSEnabled")
                if isinstance(raw_dns, bool):
                    dns_enabled = raw_dns
        except json.JSONDecodeError:
            pass

    if rt == "podman" and dns_enabled is False:
        die(f"network '{network}' has dns_enabled=false; recreate it so container name resolution works")

    unpriv_start: int | None = None
    unpriv_path = Path("/proc/sys/net/ipv4/ip_unprivileged_port_start")
    if unpriv_path.is_file():
        try:
            unpriv_start = int(unpriv_path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            unpriv_start = None

    return {
        "network": network,
        "runtime": rt,
        "created": created,
        "driver": driver,
        "dns_enabled": dns_enabled,
        "unprivileged_port_start": unpriv_start,
    }


def validate_caddyfile(
    caddyfile_path: Path | None = None,
    *,
    runtime: str | None = None,
    image: str = DEFAULT_CADDY_IMAGE,
) -> tuple[bool, str]:
    """Validate a Caddyfile using `caddy validate` inside the pinned Caddy container."""
    rt = runtime or get_runtime()
    tmp_path: Path | None = None
    try:
        if caddyfile_path is None:
            fd, tmp_name = tempfile.mkstemp(prefix="llama-handler-caddyfile-")
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(asset_text("Caddyfile"))
            os.chmod(tmp_path, 0o644)
            target = tmp_path
        else:
            target = caddyfile_path.expanduser().resolve()
            if not target.is_file():
                die(f"Caddyfile not found: {target}")

        res = run_cmd(
            [
                rt,
                "run",
                "--rm",
                "-e",
                "PROXY_REMOTE_HOST=llm.internal",
                "-e",
                f"PROXY_HTTPS_PORT={DEFAULT_HTTPS_PORT}",
                "-e",
                "LLM_PROXY_API_KEY=validation-placeholder",
                "-e",
                "RADIANCE_API_KEY=validation-placeholder",
                "-v",
                f"{target}:/etc/caddy/Caddyfile:ro",
                image,
                "caddy",
                "validate",
                "--config",
                "/etc/caddy/Caddyfile",
            ],
            capture=True,
            check=False,
        )
        output = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        return res.returncode == 0, output
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def init_reverse_proxy(
    *,
    remote_host: str | None = None,
    https_port: int = DEFAULT_HTTPS_PORT,
    tls_mode: str = "internal",
    network: str = DEFAULT_PROXY_NETWORK,
    force: bool = False,
    install_quadlet: bool = True,
    home: Path | None = None,
    runtime: str | None = None,
    ensure_net: bool = True,
) -> dict[str, Any]:
    """Provision reverse-proxy config (`Caddyfile`, `proxy.env`, `proxy-client.sh`, optional Quadlet)."""
    rt = runtime or get_runtime()
    proxy_dir = default_proxy_dir(home=home)
    caddyfile_path = proxy_dir / "Caddyfile"
    env_path = proxy_dir / "proxy.env"
    client_sh_path = proxy_dir / "proxy-client.sh"
    quadlet_path = default_quadlet_path(home=home)

    net_info: dict[str, Any] | None = None
    if ensure_net:
        net_info = ensure_proxy_network(network, runtime=rt)

    wrote: list[str] = []

    if force or not caddyfile_path.exists():
        _write_file_mode(caddyfile_path, asset_text("Caddyfile"), 0o644)
        wrote.append(str(caddyfile_path))

    eff_host = (remote_host or _detect_remote_host()).strip()
    tls_directive = "internal" if tls_mode == "internal" else tls_mode
    if force or not env_path.exists():
        proxy_key = secrets.token_hex(32)
        rad_key = secrets.token_hex(32)
        env_content = (
            f"CADDY_VERSION={DEFAULT_CADDY_VERSION}\n"
            f"PROXY_REMOTE_HOST={eff_host}\n"
            f"PROXY_HTTPS_PORT={https_port}\n"
            "RADIANCE_UPSTREAM=radiance:8080\n"
            "LLAMACPP_UPSTREAM=llama-rocm:8080\n"
            f"TLS_MODE={tls_mode}\n"
            f"CADDY_TLS_DIRECTIVE={tls_directive}\n"
            f"LLM_PROXY_API_KEY={proxy_key}\n"
            f"RADIANCE_API_KEY={rad_key}\n"
        )
        _write_file_mode(env_path, env_content, 0o600)
        wrote.append(str(env_path))

    if force or not client_sh_path.exists():
        client_sh = (
            "# Managed by `llama-handler reverse-proxy init` (0600)\n"
            'if [ -r "$HOME/.config/llama-handler/proxy.env" ]; then\n'
            "    set -a\n"
            '    . "$HOME/.config/llama-handler/proxy.env"\n'
            "    set +a\n"
            "fi\n"
            'export NODE_EXTRA_CA_CERTS="$HOME/.config/llama-handler/certs/caddy-root.crt"\n'
            'export SSL_CERT_FILE="$HOME/.config/llama-handler/certs/ca-bundle.crt"\n'
            'export CURL_CA_BUNDLE="$HOME/.config/llama-handler/certs/ca-bundle.crt"\n'
        )
        _write_file_mode(client_sh_path, client_sh, 0o600)
        wrote.append(str(client_sh_path))

    quadlet_installed = False
    if install_quadlet and rt == "podman":
        q_content = asset_text("caddy-llm.container")
        if network != DEFAULT_PROXY_NETWORK:
            q_content = q_content.replace(f"Network={DEFAULT_PROXY_NETWORK}", f"Network={network}")
        if https_port != DEFAULT_HTTPS_PORT:
            q_content = q_content.replace(
                f"PublishPort={DEFAULT_HTTPS_PORT}:{DEFAULT_HTTPS_PORT}/tcp",
                f"PublishPort={https_port}:{https_port}/tcp",
            )
        if force or not quadlet_path.exists():
            _write_file_mode(quadlet_path, q_content, 0o644)
            wrote.append(str(quadlet_path))
        quadlet_installed = True

    return {
        "runtime": rt,
        "network": net_info or {"network": network},
        "caddyfile": str(caddyfile_path),
        "env_file": str(env_path),
        "client_env_script": str(client_sh_path),
        "quadlet": str(quadlet_path) if quadlet_installed else None,
        "wrote": wrote,
    }


def _direct_container_start(
    *,
    runtime: str,
    env_file: Path,
    caddyfile: Path,
    network: str,
    https_port: int,
    image: str,
) -> None:
    if container_exists(DEFAULT_PROXY_CONTAINER):
        info = container_info(DEFAULT_PROXY_CONTAINER)
        if info and info.get("State", {}).get("Running"):
            return
        run_cmd([runtime, "start", DEFAULT_PROXY_CONTAINER], capture=True, check=True)
        return

    run_cmd(
        [
            runtime,
            "run",
            "-d",
            "--name",
            DEFAULT_PROXY_CONTAINER,
            "--restart",
            "unless-stopped",
            "--network",
            network,
            "--env-file",
            str(env_file),
            "-p",
            f"{https_port}:{https_port}/tcp",
            "-v",
            f"{caddyfile}:/etc/caddy/Caddyfile:ro",
            "-v",
            "caddy_data:/data",
            "-v",
            "caddy_config:/config",
            image,
        ],
        capture=True,
        check=True,
    )


def start_reverse_proxy(
    *,
    network: str = DEFAULT_PROXY_NETWORK,
    home: Path | None = None,
    runtime: str | None = None,
) -> str:
    """Start the Caddy reverse proxy (Quadlet `caddy-llm.service` if installed, else direct container)."""
    rt = runtime or get_runtime()
    proxy_dir = default_proxy_dir(home=home)
    env_file = proxy_dir / "proxy.env"
    caddyfile = proxy_dir / "Caddyfile"
    quadlet = default_quadlet_path(home=home)

    if not env_file.is_file() or not caddyfile.is_file():
        die(f"reverse-proxy config missing in {proxy_dir} (run `llama-handler reverse-proxy init` first)")

    ensure_proxy_network(network, runtime=rt)
    if _has_quadlet_systemd(quadlet, rt):
        _systemctl_user(["daemon-reload"], check=False)
        _systemctl_user(["start", DEFAULT_PROXY_SERVICE], check=True)
        return f"systemd:{DEFAULT_PROXY_SERVICE}"

    env_map = parse_env_file(env_file)
    port = int(env_map.get("PROXY_HTTPS_PORT") or DEFAULT_HTTPS_PORT)
    ver = env_map.get("CADDY_VERSION") or DEFAULT_CADDY_VERSION
    _direct_container_start(
        runtime=rt,
        env_file=env_file,
        caddyfile=caddyfile,
        network=network,
        https_port=port,
        image=f"docker.io/library/caddy:{ver}",
    )
    return f"container:{DEFAULT_PROXY_CONTAINER}"


def stop_reverse_proxy(*, home: Path | None = None, runtime: str | None = None) -> str:
    """Stop the Caddy reverse proxy."""
    rt = runtime or get_runtime()
    quadlet = default_quadlet_path(home=home)
    if _has_quadlet_systemd(quadlet, rt):
        _systemctl_user(["stop", DEFAULT_PROXY_SERVICE], check=False)
        return f"systemd:{DEFAULT_PROXY_SERVICE}"
    if container_exists(DEFAULT_PROXY_CONTAINER):
        run_cmd([rt, "stop", DEFAULT_PROXY_CONTAINER], capture=True, check=False)
    return f"container:{DEFAULT_PROXY_CONTAINER}"


def restart_reverse_proxy(
    *,
    network: str = DEFAULT_PROXY_NETWORK,
    home: Path | None = None,
    runtime: str | None = None,
) -> str:
    """Restart the Caddy reverse proxy."""
    rt = runtime or get_runtime()
    quadlet = default_quadlet_path(home=home)
    if _has_quadlet_systemd(quadlet, rt):
        _systemctl_user(["daemon-reload"], check=False)
        _systemctl_user(["restart", DEFAULT_PROXY_SERVICE], check=True)
        return f"systemd:{DEFAULT_PROXY_SERVICE}"
    stop_reverse_proxy(home=home, runtime=rt)
    return start_reverse_proxy(network=network, home=home, runtime=rt)


def status_reverse_proxy(*, home: Path | None = None, runtime: str | None = None) -> dict[str, Any]:
    """Return structured status of the Caddy reverse proxy, network, config, and exported CA."""
    rt = runtime or get_runtime()
    proxy_dir = default_proxy_dir(home=home)
    env_file = proxy_dir / "proxy.env"
    caddyfile = proxy_dir / "Caddyfile"
    quadlet = default_quadlet_path(home=home)
    certs_dir = default_certs_dir(home=home)

    env_map = parse_env_file(env_file) if env_file.is_file() else {}
    port = int(env_map.get("PROXY_HTTPS_PORT") or DEFAULT_HTTPS_PORT)
    remote_host = env_map.get("PROXY_REMOTE_HOST") or ""
    tls_mode = env_map.get("TLS_MODE") or "internal"

    service_state: str | None = None
    if _has_quadlet_systemd(quadlet, rt):
        res = _systemctl_user(["is-active", DEFAULT_PROXY_SERVICE], check=False)
        service_state = (res.stdout or res.stderr or "unknown").strip()

    cinfo = container_info(DEFAULT_PROXY_CONTAINER)
    container_state = "not-created"
    networks: list[str] = []
    if cinfo:
        st = cinfo.get("State") or {}
        container_state = "running" if st.get("Running") else str(st.get("Status") or "stopped")
        net_map = (cinfo.get("NetworkSettings") or {}).get("Networks") or {}
        if isinstance(net_map, dict):
            networks = sorted(net_map.keys())

    ca_cert = certs_dir / "caddy-root.crt"
    ca_bundle = certs_dir / "ca-bundle.crt"

    return {
        "runtime": rt,
        "container": DEFAULT_PROXY_CONTAINER,
        "container_state": container_state,
        "networks": networks,
        "systemd_service": DEFAULT_PROXY_SERVICE if service_state is not None else None,
        "systemd_state": service_state,
        "caddyfile": str(caddyfile),
        "caddyfile_exists": caddyfile.is_file(),
        "env_file": str(env_file),
        "env_file_exists": env_file.is_file(),
        "tls_mode": tls_mode,
        "https_port": port,
        "local_v1_url": f"https://localhost:{port}/v1",
        "remote_v1_url": f"https://{remote_host}:{port}/v1" if remote_host else None,
        "ca_cert": str(ca_cert) if ca_cert.is_file() else None,
        "ca_bundle": str(ca_bundle) if ca_bundle.is_file() else None,
    }


def export_ca(
    *,
    out_dir: Path | None = None,
    container: str = DEFAULT_PROXY_CONTAINER,
    runtime: str | None = None,
    system_ca_candidates: tuple[Path, ...] = _SYSTEM_CA_CANDIDATES,
    wait_seconds: int = 15,
) -> dict[str, Any]:
    """Export ONLY Caddy's public internal root CA (`root.crt`) and build a combined user CA bundle."""
    rt = runtime or get_runtime()
    dest_dir = out_dir.expanduser().resolve() if out_dir is not None else default_certs_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)

    found = False
    for _ in range(max(1, wait_seconds)):
        chk = run_cmd(
            [rt, "exec", container, "test", "-f", CADDY_INTERNAL_CA_PATH],
            capture=True,
            check=False,
        )
        if chk.returncode == 0:
            found = True
            break
        time.sleep(1.0)
    if not found:
        die(
            f"'{CADDY_INTERNAL_CA_PATH}' not found in container '{container}' "
            "(is the reverse proxy running with TLS_MODE=internal?)"
        )

    ca_crt = dest_dir / "caddy-root.crt"
    ca_bundle = dest_dir / "ca-bundle.crt"

    fd, tmp_name = tempfile.mkstemp(dir=str(dest_dir), prefix=".caddy-root.")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        run_cmd([rt, "cp", f"{container}:{CADDY_INTERNAL_CA_PATH}", str(tmp_path)], capture=True, check=True)
        pem_text = tmp_path.read_text(encoding="utf-8")
        if "PRIVATE KEY" in pem_text:
            die("refusing to export certificate file containing private key material")
        if "BEGIN CERTIFICATE" not in pem_text:
            die("exported file is not a valid PEM X.509 certificate")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, ca_crt)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    bundle_written: Path | None = None
    for sys_bundle in system_ca_candidates:
        if sys_bundle.is_file():
            combined = sys_bundle.read_text(encoding="utf-8").rstrip("\n") + "\n" + pem_text
            _write_file_mode(ca_bundle, combined, 0o644)
            bundle_written = ca_bundle
            break

    return {
        "ca_cert": str(ca_crt),
        "ca_bundle": str(bundle_written) if bundle_written is not None else None,
    }


@dataclass(frozen=True)
class VerifyCheck:
    name: str
    status: str  # "pass" | "fail" | "skip"
    detail: str
    elapsed_ms: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass
class VerifyReport:
    local_base: str
    remote_base: str
    ca_cert: str | None
    checks: list[VerifyCheck] = field(default_factory=list)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.status == "pass")

    @property
    def failed(self) -> int:
        return sum(1 for c in self.checks if c.status == "fail")

    @property
    def skipped(self) -> int:
        return sum(1 for c in self.checks if c.status == "skip")

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "local_base": self.local_base,
            "remote_base": self.remote_base,
            "ca_cert": self.ca_cert,
            "summary": {"passed": self.passed, "failed": self.failed, "skipped": self.skipped},
            "checks": [c.as_dict() for c in self.checks],
        }


def _https_get(
    url: str,
    *,
    api_key: str | None,
    ssl_ctx: ssl.SSLContext,
    timeout: float = 10.0,
) -> tuple[int, str, int]:
    """Perform a strict-TLS HTTPS GET and return `(http_status, body, elapsed_ms)`."""
    req = urllib.request.Request(url, method="GET")  # noqa: S310 - HTTPS URL constructed internally
    if api_key is not None:
        req.add_header("Authorization", f"Bearer {api_key}")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:  # noqa: S310
            body = resp.read().decode("utf-8", errors="replace")
            return int(resp.status), body, int((time.monotonic() - t0) * 1000)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), body, int((time.monotonic() - t0) * 1000)
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return 0, str(exc), int((time.monotonic() - t0) * 1000)


def _is_container_running(name: str, runtime: str) -> bool:
    res = run_cmd([runtime, "inspect", "-f", "{{.State.Running}}", name], capture=True, check=False)
    return res.returncode == 0 and (res.stdout or "").strip() == "true"


def verify_reverse_proxy(
    *,
    env_file: Path | None = None,
    cacert: Path | None = None,
    test_recovery: str | None = None,
    home: Path | None = None,
    runtime: str | None = None,
) -> VerifyReport:
    """Run strict CA-verified end-to-end TLS, routing, auth, admin-block, and 503 checks."""
    rt = runtime or get_runtime()
    proxy_dir = default_proxy_dir(home=home)
    resolved_env = env_file.expanduser().resolve() if env_file is not None else (proxy_dir / "proxy.env")
    if not resolved_env.is_file():
        die(f"proxy env file not found: {resolved_env} (run `llama-handler reverse-proxy init`)")

    env_map = parse_env_file(resolved_env)
    remote_host = env_map.get("PROXY_REMOTE_HOST", "").strip()
    api_key = env_map.get("LLM_PROXY_API_KEY", "").strip()
    if not remote_host:
        die(f"PROXY_REMOTE_HOST must be set in {resolved_env}")
    if not api_key:
        die(f"LLM_PROXY_API_KEY must be set in {resolved_env}")

    port = int(env_map.get("PROXY_HTTPS_PORT") or DEFAULT_HTTPS_PORT)
    tls_mode = env_map.get("TLS_MODE") or "internal"

    resolved_ca: Path | None = None
    if cacert is not None:
        resolved_ca = cacert.expanduser().resolve()
    elif tls_mode == "internal":
        cand = default_certs_dir(home=home) / "caddy-root.crt"
        if cand.is_file():
            resolved_ca = cand

    ssl_ctx = ssl.create_default_context(cafile=str(resolved_ca) if resolved_ca else None)
    local_base = f"https://localhost:{port}"
    remote_base = f"https://{remote_host}:{port}"
    report = VerifyReport(
        local_base=local_base,
        remote_base=remote_base,
        ca_cert=str(resolved_ca) if resolved_ca else None,
    )

    rad_running = _is_container_running("radiance", rt)
    llama_running = _is_container_running("llama-rocm", rt)

    # 1. Unified active-engine endpoint (/v1/models)
    if rad_running or llama_running:
        code, body, ms = _https_get(f"{local_base}/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
        ok = code == 200 and '"data"' in body
        report.checks.append(
            VerifyCheck(
                name="unified_v1_models",
                status="pass" if ok else "fail",
                detail=f"GET {local_base}/v1/models -> HTTP {code}",
                elapsed_ms=ms,
            )
        )

    # 2. Radiance localhost & remote (or fail-fast 503 if stopped)
    if rad_running:
        code, body, ms = _https_get(f"{local_base}/radiance/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
        ok = code == 200 and '"object":"list"' in body
        report.checks.append(
            VerifyCheck(
                name="radiance_local",
                status="pass" if ok else "fail",
                detail=f"GET {local_base}/radiance/v1/models -> HTTP {code}",
                elapsed_ms=ms,
            )
        )
        code, body, ms = _https_get(f"{remote_base}/radiance/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
        ok = code == 200 and '"object":"list"' in body
        report.checks.append(
            VerifyCheck(
                name="radiance_remote_tls",
                status="pass" if ok else "fail",
                detail=f"GET {remote_base}/radiance/v1/models -> HTTP {code} (TLS verified)",
                elapsed_ms=ms,
            )
        )
    else:
        code, body, ms = _https_get(f"{local_base}/radiance/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
        ok = code == 503 and '"resource_unavailable"' in body and ms < 3000
        report.checks.append(
            VerifyCheck(
                name="radiance_stopped_503",
                status="pass" if ok else "fail",
                detail=f"Stopped radiance -> HTTP {code} in {ms}ms (<3000ms expected)",
                elapsed_ms=ms,
            )
        )

    # 3. llama.cpp localhost (200 if running, fail-fast 503 if stopped)
    if llama_running:
        code, body, ms = _https_get(f"{local_base}/llamacpp/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
        ok = code == 200 and '"data"' in body
        report.checks.append(
            VerifyCheck(
                name="llamacpp_local",
                status="pass" if ok else "fail",
                detail=f"GET {local_base}/llamacpp/v1/models -> HTTP {code}",
                elapsed_ms=ms,
            )
        )
    else:
        code, body, ms = _https_get(f"{local_base}/llamacpp/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
        ok = code == 503 and '"resource_unavailable"' in body and ms < 3000
        report.checks.append(
            VerifyCheck(
                name="llamacpp_stopped_503",
                status="pass" if ok else "fail",
                detail=f"Stopped llama-rocm -> HTTP {code} resource_unavailable in {ms}ms",
                elapsed_ms=ms,
            )
        )

    # 4. Admin routes blocked (403) unauthenticated & authenticated
    for auth_label, tok in (("admin_blocked_unauth", None), ("admin_blocked_auth", api_key)):
        code, _, ms = _https_get(f"{remote_base}/radiance/admin/fleet", api_key=tok, ssl_ctx=ssl_ctx)
        report.checks.append(
            VerifyCheck(
                name=auth_label,
                status="pass" if code == 403 else "fail",
                detail=f"GET {remote_base}/radiance/admin/fleet -> HTTP {code} (expected 403)",
                elapsed_ms=ms,
            )
        )

    # 5. Unauthenticated inference rejected (401) & unknown route (404)
    code, _, ms = _https_get(f"{remote_base}/radiance/v1/models", api_key=None, ssl_ctx=ssl_ctx)
    report.checks.append(
        VerifyCheck(
            name="inference_requires_auth",
            status="pass" if code == 401 else "fail",
            detail=f"Unauthenticated GET {remote_base}/radiance/v1/models -> HTTP {code} (expected 401)",
            elapsed_ms=ms,
        )
    )

    code, _, ms = _https_get(f"{local_base}/nonexistent", api_key=api_key, ssl_ctx=ssl_ctx)
    report.checks.append(
        VerifyCheck(
            name="unknown_path_404",
            status="pass" if code == 404 else "fail",
            detail=f"GET {local_base}/nonexistent -> HTTP {code} (expected 404)",
            elapsed_ms=ms,
        )
    )

    # 6. Optional live stop -> 503 -> restart -> 200 recovery without Caddy restart
    if test_recovery:
        prefix = "/llamacpp" if test_recovery.startswith("llama-") else "/radiance"
        was_running = _is_container_running(test_recovery, rt)
        if was_running:
            run_cmd([rt, "stop", test_recovery], capture=True, check=True)
        code, body, ms = _https_get(f"{local_base}{prefix}/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
        ok_stop = code == 503 and '"resource_unavailable"' in body and ms < 3000
        report.checks.append(
            VerifyCheck(
                name="recovery_stopped_503",
                status="pass" if ok_stop else "fail",
                detail=f"Recovery stop '{test_recovery}' -> HTTP {code} in {ms}ms",
                elapsed_ms=ms,
            )
        )
        run_cmd([rt, "start", test_recovery], capture=True, check=True)
        recovered = False
        last_code = 0
        for _ in range(45):
            last_code, _, _ = _https_get(f"{local_base}{prefix}/v1/models", api_key=api_key, ssl_ctx=ssl_ctx)
            if last_code == 200:
                recovered = True
                break
            time.sleep(1.0)
        report.checks.append(
            VerifyCheck(
                name="recovery_restarted_200",
                status="pass" if recovered else "fail",
                detail=f"Recovery start '{test_recovery}' -> HTTP {last_code} (no Caddy restart)",
            )
        )
        if not was_running:
            run_cmd([rt, "stop", test_recovery], capture=True, check=False)

    return report
