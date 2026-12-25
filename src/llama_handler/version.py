"""Version and Variant A git commit provenance formatting for `--version`."""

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
    """Resolved version and Variant A git commit provenance."""

    version: str
    commit: str | None = None
    commits_since_tag: int | None = None
    dirty: bool = False
    date: str | None = None
    base_tag: str | None = None
    base_tag_commit: str | None = None

    @property
    def is_release(self) -> bool:
        """True iff HEAD is on a clean exact release tag."""
        return self.base_tag is not None and self.commits_since_tag == 0 and not self.dirty

    @property
    def display_version(self) -> str:
        """Variant A version string: `<version>` on clean exact tag, `<version>-<sha>[-dirty]` otherwise."""
        if not self.commit or self.is_release:
            return self.version
        dirty_suffix = "-dirty" if self.dirty else ""
        return f"{self.version}-{self.commit}{dirty_suffix}"

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "display_version": self.display_version,
            "is_release": self.is_release,
            "commit": self.commit,
            "commits_since_tag": self.commits_since_tag,
            "dirty": self.dirty,
            "date": self.date,
            "base_tag": self.base_tag,
            "base_tag_commit": self.base_tag_commit,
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
    """Query live git metadata (`git describe --tags --long --dirty --abbrev=7` + ISO-8601 `%cI`)."""
    date = _run_git(["show", "-s", "--format=%cI", "HEAD"], repo_root) or None
    described = _run_git(["describe", "--tags", "--long", "--dirty", "--abbrev=7"], repo_root)
    if described:
        m = _GIT_DESCRIBE_RE.match(described)
        if m:
            tag = m.group("tag")
            distance = int(m.group("distance"))
            commit = m.group("commit")
            dirty = bool(m.group("dirty"))
            base_ver = tag[1:] if tag.startswith("v") and len(tag) > 1 and tag[1].isdigit() else tag
            base_tag_commit = _run_git(["rev-parse", "--short=7", f"{tag}^{{commit}}"], repo_root) or None
            return VersionInfo(
                version=base_ver or __version__,
                commit=commit,
                commits_since_tag=distance,
                dirty=dirty,
                date=date,
                base_tag=tag,
                base_tag_commit=base_tag_commit,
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
        base_tag_commit=None,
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
        base_tag_commit=str(getattr(mod, "BASE_TAG_COMMIT", "")) or None,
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
    """Format `--version` using Variant A provenance and full ISO-8601 commit timestamp.

    Examples:
      - Release (clean):
        `llama-handler 0.3.0 (964d15d, 2026-12-14T12:00:00Z)`
      - Release (dirty):
        `llama-handler 0.3.0-964d15d-dirty (at v0.3.0 (964d15d), dirty, 2026-12-14T12:00:00Z)`
      - Post-release (clean):
        `llama-handler 0.3.0-347fdd9 (3 commits ahead of v0.3.0 (964d15d), 2026-12-21T12:00:00Z)`
      - Post-release (dirty):
        `llama-handler 0.3.0-347fdd9-dirty (3 commits ahead of v0.3.0 (964d15d), dirty, ...)`
    """
    vi = info if info is not None else get_version_info()
    if not vi.commit:
        return f"{prog} {vi.version}"

    details: list[str] = []
    if vi.is_release:
        details.append(vi.commit)
    elif vi.base_tag is not None and vi.commits_since_tag is not None:
        tag_ref = f"{vi.base_tag} ({vi.base_tag_commit})" if vi.base_tag_commit else vi.base_tag
        if vi.commits_since_tag == 0:
            details.append(f"at {tag_ref}")
        else:
            noun = "commit" if vi.commits_since_tag == 1 else "commits"
            details.append(f"{vi.commits_since_tag} {noun} ahead of {tag_ref}")
    if vi.dirty:
        details.append("dirty")
    if vi.date:
        details.append(vi.date)

    suffix = f" ({', '.join(details)})" if details else ""
    return f"{prog} {vi.display_version}{suffix}"
