"""Stateful log parser for llama.cpp (`llama-rocm` / `llama-vulkan`) containers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from llama_handler.hardware import CpuInfo, HardwareProfile
from llama_handler.metrics.containers import ContainerMeta
from llama_handler.metrics.identity import ModelIdentity, resolve_model_identity
from llama_handler.metrics.records import (
    MetricRecord,
    parse_llama_uptime_s,
    split_timestamped_line,
)

_LLAMA_HEADER_RE = re.compile(
    r"^(?:\[(?P<worker>\d+)\]\s+)?"
    r"(?P<ets>\d+\.\d{2}\.\d{3}\.\d{3})\s+"
    r"(?P<lvl>[IWEDV])\s+"
    r"(?P<tag>\S+)\s+"
    r"(?P<func>[^:]+): ?(?P<msg>.*)$"
)
_LLAMA_SPAWN_RE = re.compile(r"spawning server instance with name=(?P<model>\S+) on port (?P<port>\d+)")
_LLAMA_LOAD_MODEL_RE = re.compile(r"loading model '(?P<model>[^']+)'")
_LLAMA_MTP_PATH_RE = re.compile(r"creating MTP draft context against the target model '(?P<path>[^']+)'")
_LLAMA_INIT_SLOTS_RE = re.compile(
    r"initializing,\s*n_slots\s*=\s*(?P<slots>\d+),\s*n_ctx_slot\s*=\s*(?P<ctx>\d+)"
)
_LLAMA_EXIT_RE = re.compile(r"instance name=(?P<model>\S+) exited with status (?P<code>-?\d+)")

_LLAMA_SLOT_BODY_RE = re.compile(r"^id\s+(?P<slot>-?\d+)\s*\|\s*task\s+(?P<task>-?\d+)\s*\|\s*(?P<body>.*)$")
_LLAMA_SELECT_LCP_RE = re.compile(
    r"selected slot by LCP similarity,\s*f_sim_best\s*=\s*(?P<sim>[0-9.]+).*?f_keep\s*=\s*(?P<keep>[0-9.]+)"
)
_LLAMA_TG_TICK_RE = re.compile(
    r"n_gen\s*=\s*(?P<ngen>\d+),\s*tg\s*=\s*(?P<tg>[0-9.]+)\s*t/s,\s*tg_3s\s*=\s*(?P<tg3s>[0-9.]+)\s*t/s"
)
_LLAMA_PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<tok>\d+)\s*tokens\s*"
    r"\(\s*(?P<mspt>[0-9.]+)\s*ms per token,\s*(?P<tps>[0-9.]+)\s*tokens per second\)"
)
_LLAMA_EVAL_RE = re.compile(
    r"^eval time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<tok>\d+)\s*tokens\s*"
    r"\(\s*(?P<mspt>[0-9.]+)\s*ms per token,\s*(?P<tps>[0-9.]+)\s*tokens per second\)"
)
_LLAMA_TOTAL_RE = re.compile(r"total time\s*=\s*(?P<ms>[0-9.]+)\s*ms\s*/\s*(?P<tok>\d+)\s*tokens")
_LLAMA_GRAPHS_REUSED_RE = re.compile(r"graphs reused\s*=\s*(?P<n>\d+)")
_LLAMA_GRAPH_REALLOCS_RE = re.compile(r"graph reallocs\s*=\s*(?P<same>\d+)\s*/\s*(?P<changed>\d+)")
_LLAMA_DRAFT_ACCEPT_RE = re.compile(
    r"draft acceptance\s*=\s*(?P<rate>[0-9.]+)\s*"
    r"\(\s*(?P<acc>\d+)\s*accepted\s*/\s*(?P<gen>\d+)\s*generated\)"
    r"(?:,\s*mean len\s*=\s*(?P<mlen>[0-9.]+))?"
)
_LLAMA_RELEASE_RE = re.compile(
    r"stop processing:\s*n_tokens\s*=\s*(?P<ntok>\d+),\s*truncated\s*=\s*(?P<trunc>\d+)"
)
_LLAMA_EXC_RE = re.compile(r"got exception:\s*(?P<payload>\{.*\})")


@dataclass
class _LlamaSlotSelect:
    reason: str
    similarity: float | None = None
    keep_ratio: float | None = None


@dataclass
class _LlamaWorkerState:
    worker_id: str
    restart_seq: int = 0
    model_alias: str | None = None
    hf_repo: str | None = None
    model_path_hint: str | None = None
    draft_mechanism: str | None = None
    draft_n_max: int | None = None
    configured_parallel: int | None = None
    n_ctx_slot: int | None = None
    kv_cache_dtype: str | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    raw_args: list[str] = field(default_factory=list)
    load_started_at: datetime | None = None
    pending_cold_start: bool = False
    pending_load_ms: float | None = None
    pending_select: dict[int, _LlamaSlotSelect] = field(default_factory=dict)
    active: dict[tuple[int, int], _LlamaPendingReq] = field(default_factory=dict)


@dataclass
class _LlamaPendingReq:
    worker_id: str
    restart_seq: int
    slot_id: int
    task_id: int
    started_at_utc: datetime | None
    engine_ts_start_raw: str | None
    select: _LlamaSlotSelect | None = None
    cold_start: bool = False
    model_load_ms: float | None = None
    tg_3s_values: list[float] = field(default_factory=list)
    has_timing: bool = False
    prompt_tokens: int | None = None
    prompt_eval_ms: float | None = None
    prompt_ms_per_token: float | None = None
    prompt_tps: float | None = None
    eval_tokens: int | None = None
    eval_ms: float | None = None
    eval_ms_per_token: float | None = None
    eval_tps: float | None = None
    total_tokens: int | None = None
    total_ms: float | None = None
    graphs_reused: int | None = None
    graph_reallocs_same: int | None = None
    graph_reallocs_changed: int | None = None
    draft_acceptance_rate: float | None = None
    draft_tokens_accepted: int | None = None
    draft_tokens_generated: int | None = None
    draft_mean_accepted_len: float | None = None


def _parse_argv_pairs(argv: list[str]) -> dict[str, str]:
    """Extract `--flag value` pairs from a llama-server argument list."""
    parsed: dict[str, str] = {}
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--"):
            if "=" in tok:
                k, v = tok.split("=", 1)
                parsed[k] = v
                i += 1
            elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                parsed[tok] = argv[i + 1]
                i += 2
            else:
                parsed[tok] = "true"
                i += 1
        else:
            i += 1
    return parsed


def _apply_worker_args(worker: _LlamaWorkerState, argv: list[str]) -> None:
    worker.raw_args = list(argv)
    opts = _parse_argv_pairs(argv)
    if "--alias" in opts:
        worker.model_alias = opts["--alias"]
    if "--hf-repo" in opts:
        worker.hf_repo = opts["--hf-repo"]
    if "--model" in opts:
        worker.model_path_hint = opts["--model"]
    if "--spec-type" in opts:
        worker.draft_mechanism = opts["--spec-type"]
    elif "--model-draft" in opts or "--hf-repo-draft" in opts:
        worker.draft_mechanism = "draft-model"
    if "--spec-draft-n-max" in opts and opts["--spec-draft-n-max"].isdigit():
        worker.draft_n_max = int(opts["--spec-draft-n-max"])
    elif "--draft-max" in opts and opts["--draft-max"].isdigit():
        worker.draft_n_max = int(opts["--draft-max"])
    if "--parallel" in opts and opts["--parallel"].isdigit():
        worker.configured_parallel = int(opts["--parallel"])
    if "--batch-size" in opts and opts["--batch-size"].isdigit():
        worker.batch_size = int(opts["--batch-size"])
    if "--ubatch-size" in opts and opts["--ubatch-size"].isdigit():
        worker.ubatch_size = int(opts["--ubatch-size"])
    ck = opts.get("--cache-type-k")
    cv = opts.get("--cache-type-v")
    if ck and cv:
        worker.kv_cache_dtype = ck if ck == cv else f"{ck}/{cv}"
    elif ck or cv:
        worker.kv_cache_dtype = ck or cv


def parse_llama_logs(
    lines: list[str],
    *,
    meta: ContainerMeta,
    collected_at_utc: datetime,
    hardware: HardwareProfile,
    cpu: CpuInfo,
    hf_cache: Path | None = None,
) -> tuple[list[MetricRecord], dict[str, list[str]]]:
    """Parse llama.cpp router or single-server logs into consolidated MetricRecords.

    Returns `(records, collected_worker_args_by_model)`.
    """
    records: list[MetricRecord] = []
    workers: dict[str, _LlamaWorkerState] = {}
    worker_args_by_model: dict[str, list[str]] = {}
    identity_cache: dict[tuple[str | None, str | None, str | None], ModelIdentity] = {}

    restart_seq = 0
    spawning_worker_id: str | None = None
    collecting_args_for: str | None = None
    collected_argv: list[str] = []
    error_seq = 0

    def _get_identity(w: _LlamaWorkerState | None) -> ModelIdentity:
        if w is None:
            return ModelIdentity()
        key = (w.model_alias, w.model_path_hint, w.hf_repo)
        if key not in identity_cache:
            identity_cache[key] = resolve_model_identity(
                w.model_alias,
                path_hint=w.model_path_hint,
                hf_repo_hint=w.hf_repo,
                hf_cache=hf_cache,
            )
        return identity_cache[key]

    def _flush_spawn_args() -> None:
        nonlocal collecting_args_for, collected_argv
        if collecting_args_for is not None and collected_argv:
            w = workers.get(collecting_args_for)
            if w is not None:
                _apply_worker_args(w, collected_argv)
                label = w.model_alias or w.hf_repo or f"worker-{w.worker_id}"
                worker_args_by_model[label] = list(collected_argv)
        collecting_args_for = None
        collected_argv = []

    def _base_record(
        *,
        record_type: str,
        request_id: str,
        started_at: datetime | None,
        stopped_at: datetime | None,
        ets_start: str | None,
        ets_stop: str | None,
        w: _LlamaWorkerState | None,
    ) -> MetricRecord:
        ident = _get_identity(w)
        return MetricRecord(
            record_type=record_type,
            request_id=request_id,
            collected_at_utc=collected_at_utc,
            started_at_utc=started_at,
            stopped_at_utc=stopped_at,
            engine_ts_start_raw=ets_start,
            engine_ts_stop_raw=ets_stop,
            engine_uptime_start_s=parse_llama_uptime_s(ets_start),
            engine_uptime_stop_s=parse_llama_uptime_s(ets_stop),
            engine=meta.engine,
            backend=meta.backend,
            target=meta.target,
            engine_version=meta.engine_version,
            engine_revision=meta.engine_revision,
            image=meta.image,
            image_id=meta.image_id,
            image_digest=meta.image_digest,
            container_name=meta.container_name,
            container_id=meta.container_id,
            runtime=meta.runtime,
            model=ident.model,
            model_uri=ident.model_uri,
            model_repo=ident.model_repo,
            model_revision=ident.model_revision,
            model_file=ident.model_file,
            model_format=ident.model_format,
            model_quant=ident.model_quant,
            model_blob_sha256=ident.model_blob_sha256,
            configured_parallel=w.configured_parallel if w else None,
            n_ctx_slot=w.n_ctx_slot if w else None,
            draft_mechanism=(w.draft_mechanism or "none") if w else None,
            draft_n_max=w.draft_n_max if w else None,
            kv_cache_dtype=w.kv_cache_dtype if w else None,
            batch_size=w.batch_size if w else None,
            ubatch_size=w.ubatch_size if w else None,
            hardware_profile=hardware.name,
            gpu_name=hardware.label,
            gfx_target=hardware.gfx_target,
            vram_mib=hardware.vram_mib,
            host_ram_mib=hardware.ram_mib,
            unified_memory=hardware.unified_memory,
            cpu_model=cpu.model,
            cpu_cores=cpu.cores,
            cpu_threads=cpu.threads,
            cpu_governor=cpu.governor,
            cpu_epp=cpu.epp,
        )

    for raw_line in lines:
        ts, body = split_timestamped_line(raw_line)
        if not body:
            continue

        # Handle lines without structured header (e.g. `common_speculative_init_result:` has only 1 word tag)
        # Try structured header first, then fallback for single-token `I func:` lines.
        m_hdr = _LLAMA_HEADER_RE.match(body)
        if not m_hdr:
            # Handle `I common_speculative_init_result: creating MTP draft context...`
            m_simple = re.match(
                r"^(?:\[(?P<worker>\d+)\]\s+)?(?P<ets>\d+\.\d{2}\.\d{3}\.\d{3})\s+"
                r"(?P<lvl>[IWEDV])\s+(?P<func>[^:]+):\s*(?P<msg>.*)$",
                body,
            )
            if not m_simple:
                continue
            worker_id = m_simple.group("worker") or "main"
            ets = m_simple.group("ets")
            lvl = m_simple.group("lvl")
            tag = ""
            func = m_simple.group("func").strip()
            msg = m_simple.group("msg")
        else:
            worker_id = m_hdr.group("worker") or "main"
            ets = m_hdr.group("ets")
            lvl = m_hdr.group("lvl")
            tag = m_hdr.group("tag")
            func = m_hdr.group("func").strip()
            msg = m_hdr.group("msg")

        # Collect multi-line `spawning server instance with args:` items.
        if collecting_args_for is not None:
            if worker_id == "main" and tag == "srv" and func == "load" and msg.startswith("  "):
                collected_argv.append(msg.strip())
                continue
            _flush_spawn_args()

        # Router startup resets worker map (e.g. after `podman restart`).
        if worker_id == "main" and "starting server in router mode" in msg:
            restart_seq += 1
            workers.clear()
            continue

        # Router spawning a worker instance.
        if worker_id == "main" and tag == "srv" and func == "load":
            m_sp = _LLAMA_SPAWN_RE.search(msg)
            if m_sp:
                spawning_worker_id = m_sp.group("port")
                workers[spawning_worker_id] = _LlamaWorkerState(
                    worker_id=spawning_worker_id,
                    restart_seq=restart_seq,
                    model_alias=m_sp.group("model"),
                    load_started_at=ts,
                )
                continue
            if msg.strip() == "spawning server instance with args:" and spawning_worker_id is not None:
                collecting_args_for = spawning_worker_id
                collected_argv = []
                continue

        # Router worker exit.
        if worker_id == "main" and tag == "srv" and func == "run":
            m_ex = _LLAMA_EXIT_RE.search(msg)
            if m_ex:
                code = int(m_ex.group("code"))
                if code != 0 and ts is not None:
                    error_seq += 1
                    err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
                    rec = _base_record(
                        record_type="error",
                        request_id=err_id,
                        started_at=ts,
                        stopped_at=ts,
                        ets_start=ets,
                        ets_stop=ets,
                        w=None,
                    )
                    rec.model = m_ex.group("model")
                    rec.finish_reason = "error"
                    rec.error_type = "worker_exit"
                    rec.error_message = msg.strip()
                    records.append(rec)
                continue

        # Ensure worker state exists for worker-scoped lines.
        w = workers.get(worker_id)
        if w is None and worker_id != "main":
            w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
            workers[worker_id] = w

        # MTP draft model path & mechanism.
        m_mtp = _LLAMA_MTP_PATH_RE.search(msg)
        if m_mtp:
            if w is None:
                w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
                workers[worker_id] = w
            w.model_path_hint = m_mtp.group("path")
            if not w.draft_mechanism:
                w.draft_mechanism = "draft-mtp"
            continue

        # Model load / sleep / wake lifecycle.
        if func == "load_model":
            if w is None:
                w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
                workers[worker_id] = w
            m_lm = _LLAMA_LOAD_MODEL_RE.search(msg)
            if m_lm:
                # Preserve original preset alias if already known, else adopt loaded model name.
                loaded_name = m_lm.group("model")
                if not w.model_alias:
                    w.model_alias = loaded_name
                if not w.hf_repo and "/" in loaded_name:
                    w.hf_repo = loaded_name
                if w.load_started_at is None:
                    w.load_started_at = ts
                continue
            m_init = _LLAMA_INIT_SLOTS_RE.search(msg)
            if m_init:
                w.configured_parallel = int(m_init.group("slots"))
                w.n_ctx_slot = int(m_init.group("ctx"))
                if w.load_started_at is not None and ts is not None:
                    w.pending_load_ms = max(0.0, (ts - w.load_started_at).total_seconds() * 1000.0)
                    w.pending_cold_start = True
                    w.load_started_at = None
                continue

        if func == "server_run_i" and "model loaded" in msg and w is not None:
            if w.load_started_at is not None and ts is not None:
                w.pending_load_ms = max(0.0, (ts - w.load_started_at).total_seconds() * 1000.0)
                w.load_started_at = None
            w.pending_cold_start = True
            continue

        if func == "handle_sleep" and w is not None:
            if "exiting sleeping state" in msg:
                w.load_started_at = ts
            continue

        # Errors / exceptions (HTTP 4xx/5xx, client disconnect, server errors).
        if lvl in {"W", "E"}:
            m_exc = _LLAMA_EXC_RE.search(msg)
            if m_exc and ts is not None:
                error_seq += 1
                err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
                err_type = "http_exception"
                err_msg = m_exc.group("payload")
                try:
                    parsed_err = json.loads(err_msg)
                    err_obj = parsed_err.get("error") if isinstance(parsed_err, dict) else None
                    if isinstance(err_obj, dict):
                        err_type = str(err_obj.get("type") or err_obj.get("code") or err_type)
                        err_msg = str(err_obj.get("message") or err_msg)
                except json.JSONDecodeError:
                    pass
                rec = _base_record(
                    record_type="error",
                    request_id=err_id,
                    started_at=ts,
                    stopped_at=ts,
                    ets_start=ets,
                    ets_stop=ets,
                    w=w,
                )
                rec.finish_reason = "error"
                rec.error_type = err_type
                rec.error_message = err_msg
                records.append(rec)
                continue
            if lvl == "E" and ts is not None:
                error_seq += 1
                err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
                rec = _base_record(
                    record_type="error",
                    request_id=err_id,
                    started_at=ts,
                    stopped_at=ts,
                    ets_start=ets,
                    ets_stop=ets,
                    w=w,
                )
                rec.finish_reason = "error"
                rec.error_type = f"{tag}.{func}".strip(".") or "server_error"
                rec.error_message = msg.strip()
                records.append(rec)
                continue

        # Slot-level request lifecycle lines.
        if tag != "slot":
            continue
        m_slot = _LLAMA_SLOT_BODY_RE.match(msg)
        if not m_slot:
            continue
        if w is None:
            w = _LlamaWorkerState(worker_id=worker_id, restart_seq=restart_seq)
            workers[worker_id] = w

        slot_id = int(m_slot.group("slot"))
        task_id = int(m_slot.group("task"))
        slot_body = m_slot.group("body").strip()

        if func == "select":
            m_lcp = _LLAMA_SELECT_LCP_RE.search(slot_body)
            if m_lcp:
                w.pending_select[slot_id] = _LlamaSlotSelect(
                    reason="lcp",
                    similarity=float(m_lcp.group("sim")),
                    keep_ratio=float(m_lcp.group("keep")),
                )
            elif "selected slot by LRU" in slot_body:
                w.pending_select[slot_id] = _LlamaSlotSelect(reason="lru")
            continue

        if func == "launch_slot_" and "processing task" in slot_body:
            sel = w.pending_select.pop(slot_id, None)
            cold = w.pending_cold_start
            load_ms = w.pending_load_ms if cold else None
            w.pending_cold_start = False
            w.pending_load_ms = None
            w.active[(slot_id, task_id)] = _LlamaPendingReq(
                worker_id=w.worker_id,
                restart_seq=w.restart_seq,
                slot_id=slot_id,
                task_id=task_id,
                started_at_utc=ts,
                engine_ts_start_raw=ets,
                select=sel,
                cold_start=cold,
                model_load_ms=load_ms,
            )
            continue

        if func == "print_timing":
            req = w.active.get((slot_id, task_id))
            if req is None:
                # Request started before log truncation; create a synthetic shell so timing isn't lost.
                req = _LlamaPendingReq(
                    worker_id=w.worker_id,
                    restart_seq=w.restart_seq,
                    slot_id=slot_id,
                    task_id=task_id,
                    started_at_utc=None,
                    engine_ts_start_raw=None,
                )
                w.active[(slot_id, task_id)] = req

            m_tick = _LLAMA_TG_TICK_RE.search(slot_body)
            if m_tick:
                req.tg_3s_values.append(float(m_tick.group("tg3s")))
                continue
            m_pe = _LLAMA_PROMPT_EVAL_RE.search(slot_body)
            if m_pe:
                req.has_timing = True
                req.prompt_eval_ms = float(m_pe.group("ms"))
                req.prompt_tokens = int(m_pe.group("tok"))
                req.prompt_ms_per_token = float(m_pe.group("mspt"))
                req.prompt_tps = float(m_pe.group("tps"))
                continue
            m_ev = _LLAMA_EVAL_RE.match(slot_body)
            if m_ev:
                req.has_timing = True
                req.eval_ms = float(m_ev.group("ms"))
                req.eval_tokens = int(m_ev.group("tok"))
                req.eval_ms_per_token = float(m_ev.group("mspt"))
                req.eval_tps = float(m_ev.group("tps"))
                continue
            m_tot = _LLAMA_TOTAL_RE.search(slot_body)
            if m_tot:
                req.has_timing = True
                req.total_ms = float(m_tot.group("ms"))
                req.total_tokens = int(m_tot.group("tok"))
                continue
            m_gr = _LLAMA_GRAPHS_REUSED_RE.search(slot_body)
            if m_gr:
                req.graphs_reused = int(m_gr.group("n"))
                continue
            m_ga = _LLAMA_GRAPH_REALLOCS_RE.search(slot_body)
            if m_ga:
                req.graph_reallocs_same = int(m_ga.group("same"))
                req.graph_reallocs_changed = int(m_ga.group("changed"))
                continue
            m_da = _LLAMA_DRAFT_ACCEPT_RE.search(slot_body)
            if m_da:
                req.draft_acceptance_rate = float(m_da.group("rate"))
                req.draft_tokens_accepted = int(m_da.group("acc"))
                req.draft_tokens_generated = int(m_da.group("gen"))
                if m_da.group("mlen") is not None:
                    req.draft_mean_accepted_len = float(m_da.group("mlen"))
                continue
            continue

        if func == "release":
            m_rel = _LLAMA_RELEASE_RE.search(slot_body)
            if not m_rel:
                continue
            req = w.active.pop((slot_id, task_id), None)
            if req is None or ts is None:
                continue

            prefix = f"r{req.restart_seq}:" if req.restart_seq > 0 else ""
            req_id = f"{prefix}w{req.worker_id}:t{req.task_id}"
            truncated = int(m_rel.group("trunc")) != 0
            ctx_end = int(m_rel.group("ntok"))

            is_aborted = not req.has_timing
            rec = _base_record(
                record_type="error" if is_aborted else "request",
                request_id=req_id,
                started_at=req.started_at_utc,
                stopped_at=ts,
                ets_start=req.engine_ts_start_raw,
                ets_stop=ets,
                w=w,
            )
            rec.slot_id = req.slot_id
            rec.cold_start = req.cold_start
            rec.model_load_ms = req.model_load_ms
            rec.context_tokens_end = ctx_end
            rec.truncated = truncated
            if w.n_ctx_slot and w.n_ctx_slot > 0:
                rec.context_utilization = ctx_end / w.n_ctx_slot
            if req.select is not None:
                rec.slot_select_reason = req.select.reason
                rec.slot_lcp_similarity = req.select.similarity
                rec.kv_cache_keep_ratio = req.select.keep_ratio

            if is_aborted:
                rec.finish_reason = "aborted"
                rec.error_type = "aborted"
                rec.error_message = "slot released without print_timing (client aborted or failed)"
            else:
                rec.finish_reason = "truncated" if truncated else "stop"

            rec.prompt_tokens = req.prompt_tokens
            rec.prompt_eval_ms = req.prompt_eval_ms
            rec.prompt_ms_per_token = req.prompt_ms_per_token
            rec.prompt_tps = req.prompt_tps
            rec.eval_tokens = req.eval_tokens
            rec.eval_ms = req.eval_ms
            rec.eval_ms_per_token = req.eval_ms_per_token
            rec.eval_tps = req.eval_tps
            rec.total_tokens = req.total_tokens
            rec.total_ms = req.total_ms
            rec.ttft_ms = req.prompt_eval_ms
            if req.started_at_utc is not None:
                rec.wall_ms = max(0.0, (ts - req.started_at_utc).total_seconds() * 1000.0)
                if rec.total_ms is not None:
                    rec.overhead_ms = rec.wall_ms - rec.total_ms
            if req.tg_3s_values:
                rec.tg_3s_min = min(req.tg_3s_values)
                rec.tg_3s_max = max(req.tg_3s_values)
                rec.tg_3s_samples = len(req.tg_3s_values)

            rec.graphs_reused = req.graphs_reused
            rec.graph_reallocs_same = req.graph_reallocs_same
            rec.graph_reallocs_changed = req.graph_reallocs_changed
            rec.draft_acceptance_rate = req.draft_acceptance_rate
            rec.draft_tokens_accepted = req.draft_tokens_accepted
            rec.draft_tokens_generated = req.draft_tokens_generated
            rec.draft_mean_accepted_len = req.draft_mean_accepted_len
            records.append(rec)

    _flush_spawn_args()
    return records, worker_args_by_model
