"""Tests for OCI image reference parsing, version-tag ranking, and pulling."""

from __future__ import annotations

import urllib.error
from types import SimpleNamespace

from llama_handler import images


def test_parse_image_ref_and_floating_tag_detection():
    r1 = images.parse_image_ref("docker.io/stilldeadcode/radiance:latest")
    assert r1.registry == "docker.io"
    assert r1.api_host == "registry-1.docker.io"
    assert r1.repo == "stilldeadcode/radiance"
    assert r1.tag == "latest"
    assert r1.with_tag("v0.5.0") == "docker.io/stilldeadcode/radiance:v0.5.0"
    assert images.is_floating_tag(r1) is True

    r2 = images.parse_image_ref("ghcr.io/ggml-org/llama.cpp:server-rocm")
    assert r2.registry == "ghcr.io"
    assert r2.api_host == "ghcr.io"
    assert r2.repo == "ggml-org/llama.cpp"
    assert r2.tag == "server-rocm"
    assert r2.with_tag("server-rocm-b5432") == "ghcr.io/ggml-org/llama.cpp:server-rocm-b5432"
    assert images.is_floating_tag(r2) is True

    r3 = images.parse_image_ref("ghcr.io/ggml-org/llama.cpp:server-rocm-b5432")
    assert images.is_floating_tag(r3) is False

    r4 = images.parse_image_ref("docker.io/stilldeadcode/radiance:v1.2.3")
    assert images.is_floating_tag(r4) is False

    r5 = images.parse_image_ref("localhost:5000/org/img:latest")
    assert r5.registry == "localhost:5000"
    assert r5.repo == "org/img"
    assert r5.tag == "latest"

    r6 = images.parse_image_ref("ghcr.io/org/img@sha256:abcdef0123")
    assert r6.tag is None
    assert r6.digest == "sha256:abcdef0123"
    assert images.is_floating_tag(r6) is False

    r7 = images.parse_image_ref("alpine")
    assert r7.registry == "docker.io"
    assert r7.repo == "library/alpine"
    assert r7.tag == "latest"
    assert r7.with_tag("3.20") == "alpine:3.20"


def test_rank_and_pick_latest_version_tag_semver_and_builds():
    # SemVer: numerical ordering (0.10.0 > 0.9.5 > 0.9.5-rc1), ignores non-version tags
    rad_tags = ["latest", "nightly", "dev", "v0.9.5-rc1", "v0.9.5", "v0.10.0", "v0.2.1"]
    assert images.rank_version_tags("latest", rad_tags) == ["v0.10.0", "v0.9.5", "v0.9.5-rc1", "v0.2.1"]
    assert images.pick_latest_version_tag("latest", rad_tags) == "v0.10.0"

    # Build numbers: numerical ordering (b10001 > b9999), strictly scoped to channel prefix
    llama_tags = [
        "server-rocm",
        "server-rocm-b9999",
        "server-rocm-b10001",
        "server-rocm-debug",
        "server-vulkan-b12000",
    ]
    assert images.rank_version_tags("server-rocm", llama_tags) == [
        "server-rocm-b10001",
        "server-rocm-b9999",
    ]
    assert images.pick_latest_version_tag("server-rocm", llama_tags) == "server-rocm-b10001"


def test_discover_latest_version_tag_prefers_digest_match_and_handles_errors(monkeypatch, capsys):
    # Digest matching prefers the version tag sharing the pulled floating image's digest
    monkeypatch.setattr(
        images,
        "fetch_registry_tags",
        lambda ref, timeout=10.0: (["latest", "v0.9.0", "v0.10.0"], "tok"),
    )
    digests = {"v0.10.0": "sha256:newer", "v0.9.0": "sha256:match"}
    monkeypatch.setattr(
        images,
        "fetch_tag_manifest_digest",
        lambda ref, tag, token=None, timeout=10.0: digests.get(tag),
    )
    pulled = images.LocalImageInfo(
        image_id="sha256:img1",
        repo_digests=("docker.io/stilldeadcode/radiance@sha256:match",),
    )
    assert (
        images.discover_latest_version_tag("docker.io/stilldeadcode/radiance:latest", pulled_info=pulled)
        == "v0.9.0"
    )

    # Without a digest match, falls back to highest ranked tag
    pulled_other = images.LocalImageInfo(image_id="sha256:img2", repo_digests=())
    assert (
        images.discover_latest_version_tag(
            "docker.io/stilldeadcode/radiance:latest", pulled_info=pulled_other
        )
        == "v0.10.0"
    )

    # Network error degrades gracefully to None with stderr note
    def _boom(*a, **kw):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(images, "fetch_registry_tags", _boom)
    assert images.discover_latest_version_tag("docker.io/stilldeadcode/radiance:latest") is None
    assert "skipping version-tag lookup" in capsys.readouterr().err


def test_pull_image_with_version_tag_pulls_both_and_skips_pinned(monkeypatch):
    cmds: list[list[str]] = []
    inspect_seq = iter(
        [
            images.LocalImageInfo(image_id="sha256:old111"),
            images.LocalImageInfo(image_id="sha256:new222"),
        ]
    )
    monkeypatch.setattr(images, "inspect_local_image", lambda rt, img: next(inspect_seq, None))
    monkeypatch.setattr(
        images,
        "run_cmd",
        lambda cmd, **kw: (cmds.append(list(cmd)), SimpleNamespace(returncode=0, stdout="", stderr=""))[1],
    )
    monkeypatch.setattr(images, "discover_latest_version_tag", lambda img, pulled_info=None: "v0.6.1")

    res = images.pull_image_with_version_tag("podman", "docker.io/stilldeadcode/radiance:latest")
    assert res.changed is True
    assert res.version_tag == "v0.6.1"
    assert res.version_image == "docker.io/stilldeadcode/radiance:v0.6.1"
    assert res.version_pulled is True
    assert cmds == [
        ["podman", "pull", "docker.io/stilldeadcode/radiance:latest"],
        ["podman", "pull", "docker.io/stilldeadcode/radiance:v0.6.1"],
    ]

    # Pinned tag does NOT query or pull a second tag
    cmds.clear()
    res_pinned = images.pull_image_with_version_tag("podman", "docker.io/stilldeadcode/radiance:v0.6.1")
    assert res_pinned.version_tag is None
    assert cmds == [["podman", "pull", "docker.io/stilldeadcode/radiance:v0.6.1"]]
