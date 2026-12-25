"""Supply-chain security & CI/CD hardening contract tests (Epic #104)."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"
_SHA_PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}$")


def _iter_workflow_uses(doc: dict) -> list[str]:
    uses_refs: list[str] = []
    for job in (doc.get("jobs") or {}).values():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps") or []:
            if isinstance(step, dict) and isinstance(step.get("uses"), str):
                uses_refs.append(step["uses"].strip())
    return uses_refs


def test_all_github_actions_are_pinned_to_40_char_shas():
    workflow_files = sorted(WORKFLOWS_DIR.glob("*.yml"))
    assert workflow_files
    for wf in workflow_files:
        doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
        refs = _iter_workflow_uses(doc)
        assert refs, f"expected at least one action in {wf.name}"
        for ref in refs:
            assert _SHA_PIN_RE.match(ref), f"unpinned GitHub Action in {wf.name}: {ref!r}"


def test_ci_and_release_workflows_enforce_locked_sync_concurrency_and_least_privilege():
    ci_text = (WORKFLOWS_DIR / "ci.yml").read_text(encoding="utf-8")
    ci_doc = yaml.safe_load(ci_text)
    ci_on = ci_doc.get("on") or ci_doc.get(True) or {}
    assert "workflow_dispatch" in ci_on
    assert ci_doc["permissions"] == {"contents": "read"}
    assert "concurrency" in ci_doc
    assert "pull_request" in str(ci_doc["concurrency"]["cancel-in-progress"])
    assert "uv sync --locked" in ci_text
    assert "trivy fs --scanners vuln,misconfig --exit-code 1 --severity CRITICAL,HIGH ." in ci_text
    assert "sha256sum -c -" in ci_text

    rel_text = (WORKFLOWS_DIR / "release.yml").read_text(encoding="utf-8")
    rel_doc = yaml.safe_load(rel_text)
    assert rel_doc["permissions"] == {"contents": "read"}
    pub_perms = rel_doc["jobs"]["publish-release"]["permissions"]
    assert pub_perms["contents"] == "write"
    assert pub_perms["id-token"] == "write"
    assert pub_perms["attestations"] == "write"
    assert "uv sync --locked" in rel_text
    assert "actions/attest-build-provenance@" in rel_text
    assert "actions/attest-sbom@" in rel_text


def test_ci_tools_env_security_md_and_dependabot():
    tools_text = (ROOT / "ci-tools.env").read_text(encoding="utf-8")
    kv: dict[str, str] = {}
    for line in tools_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()

    assert kv["TRIVY_VERSION"] == "0.74.0"
    assert re.fullmatch(r"[0-9a-f]{64}", kv["TRIVY_LINUX_64BIT_SHA256"])
    assert re.fullmatch(r"[0-9a-f]{64}", kv["TRIVY_LINUX_ARM64_SHA256"])
    assert kv["CADDY_VERSION"] == "2.11.9-alpine"

    quadlet_text = (ROOT / "ops" / "llm-proxy" / "caddy-llm.container").read_text(encoding="utf-8")
    assert f"caddy:{kv['CADDY_VERSION']}" in quadlet_text

    sec_text = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert "gh attestation verify" in sec_text
    assert "security/advisories/new" in sec_text

    dep = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    for entry in dep["updates"]:
        assert entry["target-branch"] == "main"
        assert entry["commit-message"]["prefix"] in {"chore", "fix"}
        assert entry["commit-message"]["include"] == "scope"
