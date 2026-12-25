"""Hatchling build hook to bake git commit provenance into `llama_handler/_build_info.py`."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_GIT_DESCRIBE_RE = re.compile(r"^(?P<tag>.+)-(?P<distance>\d+)-g(?P<commit>[0-9a-fA-F]+)(?P<dirty>-dirty)?$")


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            text=True,
            capture_output=True,
            check=False,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return (res.stdout or "").strip()


class CustomBuildHook(BuildHookInterface):
    """Write `src/llama_handler/_build_info.py` during wheel/sdist builds."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        root = Path(self.root)
        target = root / "src" / "llama_handler" / "_build_info.py"
        if not (root / ".git").exists():
            return

        pkg_ver = self.metadata.version
        date = _git(["show", "-s", "--format=%cI", "HEAD"], root)
        described = _git(["describe", "--tags", "--long", "--dirty", "--abbrev=7"], root)

        commit: str | None = None
        commits_since_tag: int | None = None
        dirty = False
        base_tag: str | None = None
        base_tag_commit: str | None = None
        display_ver = pkg_ver

        if described:
            m = _GIT_DESCRIBE_RE.match(described)
            if m:
                base_tag = m.group("tag")
                commits_since_tag = int(m.group("distance"))
                commit = m.group("commit")
                dirty = bool(m.group("dirty"))
                base_tag_commit = _git(["rev-parse", "--short=7", f"{base_tag}^{{commit}}"], root)
                if base_tag.startswith("v") and len(base_tag) > 1 and base_tag[1].isdigit():
                    display_ver = base_tag[1:]
                else:
                    display_ver = base_tag
        if commit is None:
            commit = _git(["rev-parse", "--short=7", "HEAD"], root)
            dirty = bool(_git(["status", "--porcelain"], root))

        if not commit:
            return

        content = (
            '"""Auto-generated at build time by hatch_build.py; do not edit."""\n\n'
            f"VERSION = {display_ver!r}\n"
            f"COMMIT = {commit!r}\n"
            f"COMMITS_SINCE_TAG = {commits_since_tag!r}\n"
            f"DIRTY = {dirty!r}\n"
            f"DATE = {date!r}\n"
            f"BASE_TAG = {base_tag!r}\n"
            f"BASE_TAG_COMMIT = {base_tag_commit!r}\n"
        )
        target.write_text(content, encoding="utf-8")
        build_data.setdefault("artifacts", []).append("src/llama_handler/_build_info.py")
