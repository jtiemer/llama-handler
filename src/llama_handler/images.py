"""OCI image reference parsing, local digest inspection, and latest version-tag resolution."""

from __future__ import annotations

import http.client
import json
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass

from llama_handler.common import run_cmd

_BEARER_PARAM_RE = re.compile(r'([a-zA-Z0-9_]+)="([^"]*)"')
_LINK_NEXT_RE = re.compile(r'<([^>]+)>;\s*rel="next"', re.IGNORECASE)
_SEMVER_RE = re.compile(
    r"^v?(?P<major>\d+)\.(?P<minor>\d+)(?:\.(?P<patch>\d+))?(?:[-.](?P<extra>\d+))?"
    r"(?:-(?P<pre>[A-Za-z0-9.]+))?$"
)
_BUILD_RE = re.compile(r"^[br](?P<num>\d+)$", re.IGNORECASE)
_DATE_RE = re.compile(r"^(?P<y>\d{4})[-.]?(?P<m>\d{2})[-.]?(?P<d>\d{2})(?:[-.](?P<rev>\d+))?$")
_NON_VERSION_TAGS = frozenset(
    {"latest", "nightly", "dev", "devel", "edge", "main", "master", "canary", "beta", "alpha", "rc", "test"}
)
_PRERELEASE_TOKENS = ("alpha", "beta", "rc", "dev", "nightly", "canary", "pre", "debug", "pr")
_OCI_MANIFEST_ACCEPT = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)


@dataclass(frozen=True)
class ImageRef:
    """Parsed OCI image reference."""

    raw: str
    registry: str
    repo: str
    tag: str | None
    digest: str | None
    has_explicit_registry: bool = True

    @property
    def api_host(self) -> str:
        if self.registry in {"docker.io", "index.docker.io", "registry-1.docker.io"}:
            return "registry-1.docker.io"
        return self.registry

    def with_tag(self, new_tag: str) -> str:
        if self.has_explicit_registry:
            return f"{self.registry}/{self.repo}:{new_tag}"
        short_repo = self.repo[len("library/") :] if self.repo.startswith("library/") else self.repo
        return f"{short_repo}:{new_tag}"


@dataclass(frozen=True)
class LocalImageInfo:
    """Local image ID, repo digests, and OCI version label from `<runtime> image inspect`."""

    image_id: str | None = None
    repo_digests: tuple[str, ...] = ()
    oci_version: str | None = None


@dataclass(frozen=True)
class ImagePullResult:
    """Summary of pulling an image and its resolved latest version tag (if applicable)."""

    image: str
    before_id: str | None
    after_id: str | None
    version_tag: str | None = None
    version_image: str | None = None
    version_pulled: bool = False

    @property
    def changed(self) -> bool | None:
        if self.before_id is None or self.after_id is None:
            return None
        return self.before_id != self.after_id


def parse_image_ref(image: str) -> ImageRef:
    """Parse an OCI image string (`[registry/]repo[:tag][@digest]`) into an `ImageRef`."""
    raw = image.strip()
    digest: str | None = None
    body = raw
    if "@" in body:
        body, digest = body.split("@", 1)

    # Split tag only from the final path segment so registry ports (`localhost:5000/a`) stay intact.
    last_slash = body.rfind("/")
    last_colon = body.rfind(":")
    if last_colon > last_slash:
        name_part = body[:last_colon]
        tag: str | None = body[last_colon + 1 :] or None
    else:
        name_part = body
        tag = None if digest else "latest"

    parts = name_part.split("/", 1)
    if len(parts) == 2 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        registry, repo = parts[0], parts[1]
        has_explicit = True
    else:
        registry = "docker.io"
        repo = name_part if "/" in name_part else f"library/{name_part}"
        has_explicit = False

    if registry in {"docker.io", "index.docker.io"} and "/" not in repo:
        repo = f"library/{repo}"

    return ImageRef(
        raw=raw,
        registry=registry,
        repo=repo,
        tag=tag,
        digest=digest,
        has_explicit_registry=has_explicit,
    )


def _version_sort_key(ver: str) -> tuple[int, tuple[int, ...], int] | None:
    """Convert a version token (`v1.2.3`, `b5123`, `20261201`) to a comparable tuple, or None."""
    cleaned = ver.strip()
    if not cleaned or cleaned.lower() in _NON_VERSION_TAGS:
        return None

    m = _SEMVER_RE.match(cleaned)
    if m:
        major = int(m.group("major"))
        minor = int(m.group("minor"))
        patch = int(m.group("patch") or 0)
        extra = int(m.group("extra") or 0)
        pre = m.group("pre")
        if pre:
            low_pre = pre.lower()
            if any(tok in low_pre for tok in _PRERELEASE_TOKENS):
                return (3, (major, minor, patch, extra), 0)
            return (3, (major, minor, patch, extra), 1)
        return (3, (major, minor, patch, extra), 2)

    m_build = _BUILD_RE.match(cleaned)
    if m_build:
        return (2, (int(m_build.group("num")),), 2)

    m_date = _DATE_RE.match(cleaned)
    if m_date:
        return (
            1,
            (
                int(m_date.group("y")),
                int(m_date.group("m")),
                int(m_date.group("d")),
                int(m_date.group("rev") or 0),
            ),
            2,
        )

    return None


def is_floating_tag(ref: ImageRef) -> bool:
    """Return True if `ref` uses a floating tag (`:latest` or unversioned channel like `:server-rocm`)."""
    if ref.digest or not ref.tag:
        return False
    tag = ref.tag.strip()
    if tag.lower() == "latest":
        return True
    if _version_sort_key(tag) is not None:
        return False
    # Check if the last `-` segment is already a concrete version/build suffix (e.g. `server-rocm-b5123`).
    if "-" in tag:
        tail = tag.rsplit("-", 1)[1]
        if _version_sort_key(tail) is not None:
            return False
    return True


def rank_version_tags(floating_tag: str, tags: Sequence[str]) -> list[str]:
    """Filter and sort candidate version tags matching `floating_tag`, newest first."""
    tag_low = floating_tag.strip().lower()
    scored: list[tuple[tuple[int, tuple[int, ...], int], str]] = []

    if tag_low == "latest":
        for cand in tags:
            if cand.lower() == "latest":
                continue
            key = _version_sort_key(cand)
            if key is not None:
                scored.append((key, cand))
    else:
        prefix = f"{floating_tag}-"
        prefix_low = prefix.lower()
        for cand in tags:
            if not cand.lower().startswith(prefix_low):
                continue
            suffix = cand[len(prefix) :]
            if not suffix:
                continue
            key = _version_sort_key(suffix)
            if key is not None:
                scored.append((key, cand))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [t for _, t in scored]


def pick_latest_version_tag(floating_tag: str, tags: Sequence[str]) -> str | None:
    """Return the single highest version tag matching `floating_tag`, or None."""
    ranked = rank_version_tags(floating_tag, tags)
    return ranked[0] if ranked else None


def inspect_local_image(runtime: str, image: str) -> LocalImageInfo | None:
    """Inspect a local image via `<runtime> image inspect` and return its ID, digests, and version label."""
    res = run_cmd([runtime, "image", "inspect", image], capture=True, check=False)
    if res is None or res.returncode != 0 or not (res.stdout or "").strip():
        return None
    try:
        parsed = json.loads(res.stdout)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list) or not parsed or not isinstance(parsed[0], dict):
        return None
    doc = parsed[0]
    img_id = str(doc["Id"]) if doc.get("Id") else None
    raw_digests = doc.get("RepoDigests") or []
    digests = tuple(str(d) for d in raw_digests if isinstance(d, str))
    labels = (doc.get("Config") or {}).get("Labels") or {}
    oci_ver = None
    if isinstance(labels, dict):
        for k in ("org.opencontainers.image.version", "org.label-schema.version", "version"):
            if labels.get(k):
                oci_ver = str(labels[k]).strip()
                break
    return LocalImageInfo(image_id=img_id, repo_digests=digests, oci_version=oci_ver)


def short_image_id(image_id: str | None) -> str:
    """Format an image ID/digest cleanly for terminal display."""
    if not image_id:
        return "none"
    cleaned = image_id[len("sha256:") :] if image_id.startswith("sha256:") else image_id
    return cleaned[:12]


def _extract_digest_hashes(repo_digests: Sequence[str]) -> set[str]:
    hashes: set[str] = set()
    for rd in repo_digests:
        if "@" in rd:
            hashes.add(rd.split("@", 1)[1].strip())
        elif rd.startswith("sha256:"):
            hashes.add(rd.strip())
    return hashes


def _fetch_bearer_token(www_auth: str, timeout: float) -> str | None:
    """Exchange an OCI `WWW-Authenticate: Bearer ...` challenge for an anonymous pull token."""
    if not www_auth.lower().startswith("bearer "):
        return None
    params = dict(_BEARER_PARAM_RE.findall(www_auth))
    realm = params.get("realm")
    if not realm or not realm.startswith(("https://", "http://")):
        return None
    query: dict[str, str] = {}
    if params.get("service"):
        query["service"] = params["service"]
    if params.get("scope"):
        query["scope"] = params["scope"]
    token_url = realm
    if query:
        sep = "&" if "?" in realm else "?"
        token_url = f"{realm}{sep}{urllib.parse.urlencode(query)}"
    req = urllib.request.Request(token_url, headers={"Accept": "application/json"})  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - validated HTTP(S) realm
        payload = json.loads(resp.read().decode("utf-8"))
    if isinstance(payload, dict):
        tok = payload.get("token") or payload.get("access_token")
        return str(tok) if tok else None
    return None


def _oci_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    token: str | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes, str | None]:
    """Perform an OCI Distribution v2 HTTP request with transparent anonymous Bearer auth."""
    req_headers = dict(headers or {})
    if token:
        req_headers["Authorization"] = f"Bearer {token}"

    def _do(hdrs: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
        if not url.startswith(("https://", "http://")):
            raise ValueError(f"unsupported OCI registry URL scheme: {url}")
        req = urllib.request.Request(url, headers=hdrs, method=method)  # noqa: S310
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - validated HTTP(S) URL
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = b"" if method == "HEAD" else resp.read()
                return resp.status, resp_headers, body
        except urllib.error.HTTPError as exc:
            resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
            return exc.code, resp_headers, b""

    status, resp_headers, body = _do(req_headers)
    if status == 401 and "www-authenticate" in resp_headers:
        new_token = _fetch_bearer_token(resp_headers["www-authenticate"], timeout=timeout)
        if new_token:
            req_headers["Authorization"] = f"Bearer {new_token}"
            status, resp_headers, body = _do(req_headers)
            return status, resp_headers, body, new_token
    return status, resp_headers, body, token


def fetch_registry_tags(
    ref: ImageRef,
    *,
    timeout: float = 10.0,
    max_pages: int = 8,
) -> tuple[list[str], str | None]:
    """Fetch repository tags from an OCI Distribution v2 registry.

    For channel tags (e.g. `server-rocm`), jumps directly to `?last=server-rocm-`
    and stops once tags pass that prefix so large repos stay fast.
    Returns `(tags, bearer_token)`.
    """
    if not ref.tag:
        return [], None

    prefix_filter: str | None = None
    params = {"n": "1000"}
    if ref.tag.lower() != "latest":
        prefix_filter = f"{ref.tag}-"
        params["last"] = prefix_filter

    base = f"https://{ref.api_host}"
    next_url: str | None = f"{base}/v2/{ref.repo}/tags/list?{urllib.parse.urlencode(params)}"
    token: str | None = None
    collected: list[str] = []

    for _ in range(max_pages):
        if not next_url:
            break
        status, headers, body, token = _oci_request(
            next_url,
            method="GET",
            headers={"Accept": "application/json"},
            token=token,
            timeout=timeout,
        )
        if status != 200 or not body:
            break
        data = json.loads(body.decode("utf-8"))
        page_tags = data.get("tags") if isinstance(data, dict) else None
        if not isinstance(page_tags, list) or not page_tags:
            break

        if prefix_filter:
            matched_on_page = False
            passed_prefix = False
            for t in page_tags:
                ts = str(t)
                if ts.startswith(prefix_filter):
                    collected.append(ts)
                    matched_on_page = True
                elif ts > prefix_filter:
                    passed_prefix = True
            if passed_prefix and not matched_on_page:
                break
            if passed_prefix:
                break
        else:
            collected.extend(str(t) for t in page_tags)

        link = headers.get("link") or ""
        m = _LINK_NEXT_RE.search(link)
        if not m:
            break
        rel_next = m.group(1)
        next_url = urllib.parse.urljoin(base, rel_next)

    return collected, token


def fetch_tag_manifest_digest(
    ref: ImageRef,
    tag: str,
    *,
    token: str | None = None,
    timeout: float = 10.0,
) -> str | None:
    """Return the `Docker-Content-Digest` for `ref` at `tag` via OCI `HEAD`."""
    url = f"https://{ref.api_host}/v2/{ref.repo}/manifests/{urllib.parse.quote(tag, safe='')}"
    status, headers, _, _ = _oci_request(
        url,
        method="HEAD",
        headers={"Accept": _OCI_MANIFEST_ACCEPT},
        token=token,
        timeout=timeout,
    )
    if status == 200 and headers.get("docker-content-digest"):
        return headers["docker-content-digest"].strip()
    return None


def discover_latest_version_tag(
    image: str,
    *,
    pulled_info: LocalImageInfo | None = None,
    timeout: float = 10.0,
) -> str | None:
    """Discover the most recent concrete version tag corresponding to a floating `image` tag.

    Returns the tag string (e.g. `v0.4.2` or `server-rocm-b5432`), or `None` if
    `image` is already pinned to a version/digest or discovery is unavailable.
    """
    ref = parse_image_ref(image)
    if not is_floating_tag(ref) or not ref.tag:
        return None

    try:
        tags, token = fetch_registry_tags(ref, timeout=timeout)
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        ssl.SSLError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        print(
            f"Note: could not query registry tags for '{image}' ({exc}); skipping version-tag lookup.",
            file=sys.stderr,
        )
        return None

    ranked = rank_version_tags(ref.tag, tags)
    if not ranked:
        return None

    # Prefer the highest version tag whose manifest digest matches the pulled floating tag.
    target_digests = _extract_digest_hashes(pulled_info.repo_digests) if pulled_info else set()
    if target_digests:
        for cand in ranked[:5]:
            try:
                cand_digest = fetch_tag_manifest_digest(ref, cand, token=token, timeout=timeout)
            except (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, OSError):
                break
            if cand_digest and cand_digest in target_digests:
                return cand

    return ranked[0]


def pull_image_with_version_tag(
    runtime: str,
    image: str,
    *,
    discover_version: bool = True,
) -> ImagePullResult:
    """Pull `image` and, for floating tags, also pull its most recent concrete version tag."""
    before = inspect_local_image(runtime, image)
    before_id = before.image_id if before else None

    print(f"Pulling image '{image}'...")
    run_cmd([runtime, "pull", image])

    after = inspect_local_image(runtime, image)
    after_id = after.image_id if after else None

    version_tag: str | None = None
    version_image: str | None = None
    version_pulled = False

    if discover_version:
        ref = parse_image_ref(image)
        if is_floating_tag(ref):
            version_tag = discover_latest_version_tag(image, pulled_info=after)
            if version_tag:
                version_image = ref.with_tag(version_tag)
                print(f"Pulling latest version tag '{version_image}'...")
                res = run_cmd([runtime, "pull", version_image], capture=True, check=False)
                if res is None or res.returncode == 0:
                    version_pulled = True
                else:
                    err = (res.stderr or "").strip()
                    detail = f" ({err})" if err else ""
                    print(
                        f"Warning: could not pull version tag '{version_image}'{detail}; "
                        f"continuing with '{image}'.",
                        file=sys.stderr,
                    )

    return ImagePullResult(
        image=image,
        before_id=before_id,
        after_id=after_id,
        version_tag=version_tag,
        version_image=version_image,
        version_pulled=version_pulled,
    )
