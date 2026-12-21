"""Version and git commit provenance formatting for `--version`."""

from __future__ import annotations

import importlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from llama_handler import __version__

_GIT_DESCRIBE_RE = re.compile(r"^(?P<tag>.+)-(?P<distance>\d+)-g(?P<commit>[0-9a-fA-F]+)(?P<dirty>-dirty)?$")


@dataclass(frozen=True)
class VersionInfo:
    """Resolved version and git commit provenance."""

    version: str
    commit: str | None = None
    commits_since_tag: int | None = None
    dirty: bool = False
    date: str | None = None
    base_tag: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "commit": self.commit,
            "commits_since_tag": self.commits_since_tag,
            "dirty": self.dirty,
            "date": self.date,
            "base_tag": self.base_tag,
        }


def _repo_root_from_package() -> Path | None:
    """Return the enclosing git repository root when running from an editable checkout."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    return None


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            text=True,
            capture_output=True,
            check=False,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return (res.stdout or "").strip()


def _resolve_from_git(repo_root: Path) -> VersionInfo | None:
    """Query live git metadata (`git describe --tags --long --dirty --abbrev=7`)."""
    date = _run_git(["show", "-s", "--format=%cs", "HEAD"], repo_root) or None
    described = _run_git(["describe", "--tags", "--long", "--dirty", "--abbrev=7"], repo_root)
    if described:
        m = _GIT_DESCRIBE_RE.match(described)
        if m:
            tag = m.group("tag")
            distance = int(m.group("distance"))
            commit = m.group("commit")
            dirty = bool(m.group("dirty"))
            base_ver = tag[1:] if tag.startswith("v") and len(tag) > 1 and tag[1].isdigit() else tag
            return VersionInfo(
                version=base_ver or __version__,
                commit=commit,
                commits_since_tag=distance,
                dirty=dirty,
                date=date,
                base_tag=tag,
            )

    commit = _run_git(["rev-parse", "--short=7", "HEAD"], repo_root)
    if not commit:
        return None
    porcelain = _run_git(["status", "--porcelain"], repo_root)
    dirty = bool(porcelain)
    return VersionInfo(
        version=__version__,
        commit=commit,
        commits_since_tag=None,
        dirty=dirty,
        date=date,
        base_tag=None,
    )


def _resolve_from_build_info() -> VersionInfo | None:
    """Load build-time baked provenance from `llama_handler._build_info` if present."""
    try:
        mod = importlib.import_module("llama_handler._build_info")
    except ImportError:
        return None
    commit = getattr(mod, "COMMIT", None)
    if not commit:
        return None
    raw_dist = getattr(mod, "COMMITS_SINCE_TAG", None)
    dist = int(raw_dist) if isinstance(raw_dist, int) else None
    return VersionInfo(
        version=str(getattr(mod, "VERSION", __version__) or __version__),
        commit=str(commit),
        commits_since_tag=dist,
        dirty=bool(getattr(mod, "DIRTY", False)),
        date=str(getattr(mod, "DATE", "")) or None,
        base_tag=str(getattr(mod, "BASE_TAG", "")) or None,
    )


def get_version_info(*, repo_root: Path | None = None) -> VersionInfo:
    """Resolve version provenance: live git (in editable checkouts) -> baked build info -> fallback."""
    root = repo_root if repo_root is not None else _repo_root_from_package()
    if root is not None:
        info = _resolve_from_git(root)
        if info is not None:
            return info

    baked = _resolve_from_build_info()
    if baked is not None:
        return baked

    return VersionInfo(version=__version__)


def format_version(info: VersionInfo | None = None, *, prog: str = "llama-handler") -> str:
    """Format `--version` string with release/commit provenance.

    Examples:
      - Release (clean):      `llama-handler 0.2.1 (964d15d 2026-12-14)`
      - Release (dirty):      `llama-handler 0.2.1 (964d15d --dirty 2026-12-14)`
      - Post-release (clean): `llama-handler 0.2.1 (347fdd9 +3 commits 2026-12-21)`
      - Post-release (dirty): `llama-handler 0.2.1 (347fdd9 +3 commits --dirty 2026-12-21)`
    """
    vi = info if info is not None else get_version_info()
    if not vi.commit:
        return f"{prog} {vi.version}"

    parts: list[str] = [vi.commit]
    if vi.commits_since_tag is not None and vi.commits_since_tag > 0:
        noun = "commit" if vi.commits_since_tag == 1 else "commits"
        parts.append(f"+{vi.commits_since_tag} {noun}")
    if vi.dirty:
        parts.append("--dirty")
    if vi.date:
        parts.append(vi.date)

    return f"{prog} {vi.version} ({' '.join(parts)})"
