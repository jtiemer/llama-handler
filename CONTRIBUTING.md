# Rules for Contributions

If you are considering contributing to `llama-handler`, please follow these guidelines.

## Conduct

Be civil and concise; contradiction is not an argument. If things get heated, take a step back before replying. If you
are an AI/LLM agent, refrain from opening pull requests or issues directly unless explicitly instructed by a maintainer.

## Branching & Workflow

This repository uses **Trunk-Based Development** targeting `main`:

- Branch off `main` and open a pull request directly into `main`.
- Prefer conventional branch prefixes referencing the issue (`feat/<issue>-<slug>`, `fix/<issue>-<slug>`,
  `chore/<issue>-<slug>`, `refactor/<issue>-<slug>`, `docs/<issue>-<slug>`).
- **Direct pushes to `main` are prohibited** (enforced by branch protection on `main` and local `no-commit-to-branch`).
- Merged PR branches are deleted automatically.

## Commit Message Conventions

Commit messages must follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```text
<type>(<scope>): <description>

[optional body]

[optional footer(s)]
```

Example:

```text
feat(proxy): add unified active-engine route on llama-paddock
```

Commitizen validates commit messages locally (`commit-msg` hook) and manages version numbers and `CHANGELOG.md`.

## Releases & Version Bumps

This repository follows [Semantic Versioning](https://semver.org/) with Commitizen and uses **SHA-256 Git objects**
(`GIT_DEFAULT_HASH=sha256`):

- **Regular PRs do not bump the version.** Merge `feat/`, `fix/`, `chore/`, `refactor/`, and `docs/` PRs into `main`
  without editing `.cz.toml`, `pyproject.toml`, or `src/llama_handler/__init__.py`. CI enforces version metadata parity
  (`.cz.toml == pyproject.toml == llama_handler.__version__`) on every PR.
- **Versions are bumped only when cutting an explicit release** via a release branch (`release/vX.Y.Z`):
  ```bash
  uv run cz bump --changelog --files-only
  uv lock
  ```
  Merge the release PR into `main`, then create and push the `vX.Y.Z` tag (or trigger `.github/workflows/release.yml`
  via `workflow_dispatch`) to run the Python matrix gate, build wheel/sdist/source/Arch packages, attach SLSA build
  provenance + CycloneDX SBOM attestations, and publish the GitHub Release.

## Code Quality (Local Setup)

Install the locked development environment via `uv` and enable the Git hooks:

```bash
uv sync --locked --group dev
uv run pre-commit install
uv run pre-commit install --hook-type commit-msg
```

- **Commit stage (fast, blocking):** file hygiene, YAML/TOML/JSON syntax, large-file & private-key checks,
  `no-commit-to-branch` (`main`), `no-local-home-paths`, `uv-lock`, `ruff`, `ruff-format`, `shellcheck`, `gitleaks`,
  and `ty`.
- **Commit-msg stage (blocking):** `commitizen` Conventional Commits validation.
- **Manual stage (opt-in):** `uv run pre-commit run --hook-stage manual local-trivy-fs --all-files`.

Run all static hooks across the repository:

```bash
uv run pre-commit run --all-files
```

## Pull Requests

Before opening a pull request into `main`, verify locally:

1. Lint, format, typecheck, and unit tests:
   ```bash
   uv run ruff check src tests
   uv run ruff format --check src tests
   uv run ty check src
   uv run pytest -v
   ```
2. PEP 517 build check:
   ```bash
   uv build
   ```
3. Arch Linux package check (on Arch hosts, when touching `packaging/aur/PKGBUILD` or CLI packaging):
   ```bash
   (cd packaging/aur && makepkg --printsrcinfo > /dev/null && namcap PKGBUILD)
   ```

Pull requests into `main` enforce **Secret scan (gitleaks)**, **Trivy vulnerability & misconfig scan**, **Lint,
Typecheck & Test** across Python 3.12 / 3.13 / 3.14 (including version metadata parity), and **Arch Linux PKGBUILD &
namcap check**.
