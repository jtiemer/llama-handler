# llama-handler roadmap

Status of the 2026-12-06 review findings (F1–F13, archived verbatim in
[findings.md](findings.md); each has a GitHub issue, #1–#12) and what is next.

## Phase 1 — Correctness and failure visibility

- [x] Accept global flags after subcommands (F1, #1) — `92dfb0c`, `cf2b4b8`
- [x] `shlex.split` each `--extra` value (F2, #2) — `2eb2bd9`
- [x] Health-gated create/update + `logs` subcommand (F3, #3) — `83cfe13`
- [x] Validate `presets.ini` before create/update (F4, #4) — `45622f8`

## Phase 2 — Operations and safety

- [x] `--restart` policy option (F5, #5) — `4362ec6`
- [x] Auto-detect container port; show bindings in `status` (F7, #7) — `39060ba`
- [x] Per-backend security split; loopback default + `--lan` opt-in (F6, #6) — `75886b2`
- [x] Generate `capabilities` from argparse (F8, #8) — `6576c62`

## Phase 3 — Polish

- [x] `die() -> NoReturn`; `try_api() -> dict | None` (F9+F10, #9) — `2373616`
- [x] Exact-ID match before numeric index (F11, #10) — `b8c643d`
- [x] Re-resolve model after preset reload (F12, #11) — `a326965`
- [x] `restart`/`remove` subcommands, `models --json`, repo hygiene (F13, #12) — `47a85a5`

## Next — tracked as GitHub issues (design notes inside each)

- [ ] Auto-detect container runtime, podman preferred / docker fallback (#13)
- [ ] Aggregate llama.cpp logs into parquet performance metrics (#14)
- [ ] `models add <user/repo>`: Hugging Face download via the `hf` CLI (#15)