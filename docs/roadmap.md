# llama-handler roadmap

Status 2026-12-06 review findings (F1–F13, archived verbatim in
[findings.md](findings.md); each has a GitHub issue, #1–#12) and what is next.

## Phase 1 — Correctness and failure visibility

- [x] Accept global flags after subcommands (F1, #1) — `be530ea`, `8b56577`
- [x] `shlex.split` each `--extra` value (F2, #2) — `8d65225`
- [x] Health-gated create/update + `logs` subcommand (F3, #3) — `4229a59`
- [x] Validate `presets.ini` before create/update (F4, #4) — `bdaa72b`

## Phase 2 — Operations and safety

- [x] `--restart` policy option (F5, #5) — `af0827a`
- [x] Auto-detect container port; show bindings in `status` (F7, #7) — `a850eb9`
- [x] Per-backend security split; loopback default + `--lan` opt-in (F6, #6) — `8048425`
- [x] Generate `capabilities` from argparse (F8, #8) — `f04180b`

## Phase 3 — Polish

- [x] `die() -> NoReturn`; `try_api() -> dict | None` (F9+F10, #9) — `522ba16`
- [x] Exact-ID match before numeric index (F11, #10) — `7a9448b`
- [x] Re-resolve model after preset reload (F12, #11) — `34bf866`
- [x] `restart`/`remove` subcommands, `models --json`, repo hygiene (F13, #12) — `187f936`

## v0.1 — Modular package, Radiance, Strix Halo & runtime support (#28)

- [x] Modular `src/llama_handler/` PEP 517 package (`uv`, `pyproject.toml`), Radiance fleet integration, R9700 / Strix Halo profiles, AUR `PKGBUILD`, CI/release pipeline (#28) — `affc071`, `ff7c55c`
- [x] Auto-detect container runtime, podman preferred / docker fallback (#13) — `e602654`
- [x] `models add <user/repo>`: Hugging Face download via the `hf` CLI (#15) — `84d57fc`
- [x] Health-gate `restart` & fail fast on container exit (#21) — `e62f72c`

## v0.2 — Metrics, memory reserves, modular packages & Web UI hygiene

- [x] Aggregate llama.cpp and Radiance logs into consolidated Parquet performance metrics (#14)
- [x] Configurable desktop VRAM headroom & system RAM reserves with first-run setup prompt (#29)
- [x] Mitigate port `TIME_WAIT` bind race on fast engine switching & review health-gate timeout (#30)
- [x] Audit & expand test suite and bring all documentation to full terse coverage (#31)
- [x] Split monolithic `metrics.py` and `cli.py` into packages (#43)
- [x] Enforce 110-char `E501` line-length across `src/` and `tests/` (#44)
- [x] Persist llama.cpp Web UI settings (`llama.webui` / `config import-webui`) (#35)
- [x] Isolate Web UI loopback origins (`open`/`ui`) and add `--no-webui` toggle (#34)
- [x] Add `CHANGELOG.md`, SemVer policy, and release tag version verification (#45)
- [x] Opt-in pi-agent benchmark harness with deliverable exports & fresh-context referee (#46–#50)
