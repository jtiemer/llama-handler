"""Stateful log parser for Radiance fleet containers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from llama_handler.config import MasterConfig
from llama_handler.hardware import CpuInfo, HardwareProfile
from llama_handler.metrics.containers import ContainerMeta
from llama_handler.metrics.identity import ModelIdentity, resolve_model_identity
from llama_handler.metrics.records import MetricRecord, split_timestamped_line

_RAD_LINE_RE = re.compile(r"^(?P<lvl>[IWED])\s+(?P<msg>.+)$")
_RAD_LOADING_RE = re.compile(r"^model\s+(?P<model>\S+):\s+loading\b")
_RAD_LOADED_RE = re.compile(r"^model\s+(?P<model>\S+):\s+loaded\b.*?\bin\s+(?P<secs>[0-9.]+)\s*s\b")
_RAD_SPEC_DRAFT_RE = re.compile(
    r"^speculation:\s*'(?P<mech>[^']+)'\s+(?:drafts|proposes a tree of)\s+(?P<n>\d+)"
)
_RAD_SPEC_NGRAM_RE = re.compile(r"^speculation:\s*prompt lookup only(?:\s*\(--spec-ngram\s+(?P<n>\d+)\))?")
_RAD_SPEC_OFF_RE = re.compile(r"^speculation:\s*off\b")
_RAD_KV_CACHE_RE = re.compile(r"^kv cache\s+.*?\bat\s+(?P<ctx>\d+)\b")
_RAD_MAX_IN_FLIGHT_RE = re.compile(r"^max-in-flight\s+(?P<n>\d+)")

_RAD_REQ_START_RE = re.compile(
    r"^req\s+(?P<req_id>\S+)\s+(?P<kind>\S+).*?\bmodel=(?P<model>\S+)"
    r"(?:\s+msgs=(?P<msgs>\d+)\s+tools=(?P<tools>\d+)|\s+prompts=(?P<prompts>\d+))?"
    r"\s+prompt=(?P<prompt>\d+)\s+tok\s+n=\d+\s+max_tokens=(?P<max_tok>-?\d+)"
)
_RAD_REQ_DONE_RE = re.compile(
    r"^req\s+(?P<req_id>\S+)\s+done\b.*?"
    r"\bfinish=(?P<finish>\S+)\s+"
    r"prompt=(?P<prompt>\d+)\s+\(cache\s+(?P<cache>\d+)\)\s+"
    r"gen=(?P<gen>\d+)"
    r"(?:\s+reason=(?P<reason>\d+))?\s+"
    r"ttft=(?P<ttft>-|[0-9.]+s)"
    r"(?:\s+(?P<tps>[0-9.]+)\s+tok/s)?"
    r"\s+(?P<dur>[0-9.]+)s\s*$"
)


@dataclass
class _RadModelState:
    model_id: str
    path_hint: str | None = None
    draft_mechanism: str | None = None
    draft_n_max: int | None = None
    n_ctx_slot: int | None = None
    configured_parallel: int | None = None
    kv_cache_dtype: str | None = None
    batch_size: int | None = None
    pending_cold_start: bool = False
    pending_load_ms: float | None = None


@dataclass
class _RadPendingReq:
    req_id: str
    model_id: str
    kind: str
    started_at_utc: datetime | None
    num_messages: int | None = None
    num_tools: int | None = None
    max_tokens_requested: int | None = None
    cold_start: bool = False
    model_load_ms: float | None = None


def _seed_radiance_models(
    radiance_doc: dict[str, Any] | None,
    master_config: MasterConfig | None,
) -> dict[str, _RadModelState]:
    seeded: dict[str, _RadModelState] = {}
    default_kv: str | None = None
    if isinstance(radiance_doc, dict):
        defaults = radiance_doc.get("defaults") or {}
        if isinstance(defaults, dict) and defaults.get("kv-cache-dtype"):
            default_kv = str(defaults["kv-cache-dtype"])
        models = radiance_doc.get("models") or {}
        if isinstance(models, dict):
            for mid, mcfg in models.items():
                if not isinstance(mcfg, dict):
                    continue
                st = _RadModelState(model_id=str(mid))
                if mcfg.get("model"):
                    st.path_hint = str(mcfg["model"])
                if mcfg.get("kv-cache-dtype") or default_kv:
                    st.kv_cache_dtype = str(mcfg.get("kv-cache-dtype") or default_kv)
                if isinstance(mcfg.get("max-model-len"), int):
                    st.n_ctx_slot = mcfg["max-model-len"]
                if isinstance(mcfg.get("max-num-seqs"), int):
                    st.configured_parallel = mcfg["max-num-seqs"]
                if isinstance(mcfg.get("num-speculative-tokens"), int):
                    st.draft_n_max = mcfg["num-speculative-tokens"]
                if isinstance(mcfg.get("max-num-batched-tokens"), int):
                    st.batch_size = mcfg["max-num-batched-tokens"]
                seeded[str(mid)] = st
    elif master_config is not None:
        rad_sec = master_config.raw.get("radiance") or {}
        defaults = rad_sec.get("defaults") if isinstance(rad_sec, dict) else {}
        if isinstance(defaults, dict) and defaults.get("kv-cache-dtype"):
            default_kv = str(defaults["kv-cache-dtype"])
        models = master_config.raw.get("models") or {}
        if isinstance(models, dict):
            for key, entry in models.items():
                if not isinstance(entry, dict):
                    continue
                rblock = entry.get("radiance")
                if not isinstance(rblock, dict):
                    continue
                mid = str(rblock.get("id") or key)
                st = _RadModelState(model_id=mid)
                if rblock.get("model"):
                    st.path_hint = str(rblock["model"])
                if rblock.get("kv-cache-dtype") or default_kv:
                    st.kv_cache_dtype = str(rblock.get("kv-cache-dtype") or default_kv)
                if isinstance(rblock.get("max-model-len"), int):
                    st.n_ctx_slot = rblock["max-model-len"]
                if isinstance(rblock.get("num-speculative-tokens"), int):
                    st.draft_n_max = rblock["num-speculative-tokens"]
                seeded[mid] = st
    return seeded


def parse_radiance_logs(
    lines: list[str],
    *,
    meta: ContainerMeta,
    collected_at_utc: datetime,
    hardware: HardwareProfile,
    cpu: CpuInfo,
    hf_cache: Path | None = None,
    radiance_doc: dict[str, Any] | None = None,
    master_config: MasterConfig | None = None,
) -> list[MetricRecord]:
    """Parse Radiance container logs into consolidated MetricRecords."""
    records: list[MetricRecord] = []
    models = _seed_radiance_models(radiance_doc, master_config)
    active: dict[str, _RadPendingReq] = {}
    identity_cache: dict[str, ModelIdentity] = {}
    current_loading_model: str | None = None
    error_seq = 0

    def _get_model_state(mid: str) -> _RadModelState:
        st = models.get(mid)
        if st is None:
            st = _RadModelState(model_id=mid)
            models[mid] = st
        return st

    def _get_identity(mid: str | None) -> ModelIdentity:
        if not mid:
            return ModelIdentity()
        if mid not in identity_cache:
            st = models.get(mid)
            hint = st.path_hint if st else None
            hf_hint = hint if (hint and hint.startswith("hf:")) else None
            path_hint = None if hf_hint else hint
            identity_cache[mid] = resolve_model_identity(
                mid,
                path_hint=path_hint,
                hf_repo_hint=hf_hint,
                hf_cache=hf_cache,
            )
        return identity_cache[mid]

    def _base_record(
        *,
        record_type: str,
        request_id: str,
        started_at: datetime | None,
        stopped_at: datetime | None,
        mid: str | None,
    ) -> MetricRecord:
        st = models.get(mid) if mid else None
        ident = _get_identity(mid)
        return MetricRecord(
            record_type=record_type,
            request_id=request_id,
            collected_at_utc=collected_at_utc,
            started_at_utc=started_at,
            stopped_at_utc=stopped_at,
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
            model=ident.model or mid,
            model_uri=ident.model_uri,
            model_repo=ident.model_repo,
            model_revision=ident.model_revision,
            model_file=ident.model_file,
            model_format=ident.model_format,
            model_quant=ident.model_quant,
            model_blob_sha256=ident.model_blob_sha256,
            configured_parallel=st.configured_parallel if st else None,
            n_ctx_slot=st.n_ctx_slot if st else None,
            draft_mechanism=st.draft_mechanism if st else None,
            draft_n_max=st.draft_n_max if st else None,
            kv_cache_dtype=st.kv_cache_dtype if st else None,
            batch_size=st.batch_size if st else None,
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
        m_line = _RAD_LINE_RE.match(body)
        if not m_line:
            continue
        lvl = m_line.group("lvl")
        msg = m_line.group("msg").strip()

        if lvl == "E" and ts is not None:
            error_seq += 1
            err_id = f"err-{int(ts.timestamp() * 1_000_000)}-{error_seq}"
            rec = _base_record(
                record_type="error",
                request_id=err_id,
                started_at=ts,
                stopped_at=ts,
                mid=current_loading_model,
            )
            rec.finish_reason = "error"
            rec.error_type = "radiance_error"
            rec.error_message = msg
            records.append(rec)
            continue

        m_load = _RAD_LOADING_RE.match(msg)
        if m_load:
            current_loading_model = m_load.group("model")
            _get_model_state(current_loading_model)
            continue

        m_loaded = _RAD_LOADED_RE.match(msg)
        if m_loaded:
            mid = m_loaded.group("model")
            st = _get_model_state(mid)
            st.pending_load_ms = float(m_loaded.group("secs")) * 1000.0
            st.pending_cold_start = True
            current_loading_model = mid
            continue

        if current_loading_model is not None:
            st = _get_model_state(current_loading_model)
            m_spec = _RAD_SPEC_DRAFT_RE.match(msg)
            if m_spec:
                st.draft_mechanism = m_spec.group("mech").lower()
                st.draft_n_max = int(m_spec.group("n"))
                continue
            m_ng = _RAD_SPEC_NGRAM_RE.match(msg)
            if m_ng:
                st.draft_mechanism = "ngram"
                if m_ng.group("n"):
                    st.draft_n_max = int(m_ng.group("n"))
                continue
            if _RAD_SPEC_OFF_RE.match(msg):
                st.draft_mechanism = "none"
                st.draft_n_max = 0
                continue
            m_kv = _RAD_KV_CACHE_RE.match(msg)
            if m_kv:
                st.n_ctx_slot = int(m_kv.group("ctx"))
                continue
            m_mif = _RAD_MAX_IN_FLIGHT_RE.match(msg)
            if m_mif:
                st.configured_parallel = int(m_mif.group("n"))
                continue

        m_start = _RAD_REQ_START_RE.match(msg)
        if m_start:
            req_id = m_start.group("req_id")
            mid = m_start.group("model")
            st = _get_model_state(mid)
            cold = st.pending_cold_start
            load_ms = st.pending_load_ms if cold else None
            st.pending_cold_start = False
            st.pending_load_ms = None
            raw_max = int(m_start.group("max_tok"))
            active[req_id] = _RadPendingReq(
                req_id=req_id,
                model_id=mid,
                kind=m_start.group("kind"),
                started_at_utc=ts,
                num_messages=int(m_start.group("msgs")) if m_start.group("msgs") else None,
                num_tools=int(m_start.group("tools")) if m_start.group("tools") else None,
                max_tokens_requested=raw_max if raw_max >= 0 else None,
                cold_start=cold,
                model_load_ms=load_ms,
            )
            continue

        m_done = _RAD_REQ_DONE_RE.match(msg)
        if m_done and ts is not None:
            req_id = m_done.group("req_id")
            pending = active.pop(req_id, None)
            mid = pending.model_id if pending else current_loading_model
            finish = m_done.group("finish")
            prompt_tok = int(m_done.group("prompt"))
            cache_tok = int(m_done.group("cache"))
            gen_tok = int(m_done.group("gen"))
            reason_tok = int(m_done.group("reason")) if m_done.group("reason") is not None else None
            ttft_raw = m_done.group("ttft")
            ttft_ms = float(ttft_raw[:-1]) * 1000.0 if ttft_raw != "-" else None
            eval_tps = float(m_done.group("tps")) if m_done.group("tps") is not None else None
            total_ms = float(m_done.group("dur")) * 1000.0

            is_err = finish in {"error", "cancelled", "aborted"}
            rec = _base_record(
                record_type="error" if is_err else "request",
                request_id=req_id,
                started_at=pending.started_at_utc if pending else None,
                stopped_at=ts,
                mid=mid,
            )
            if pending is not None:
                rec.request_kind = pending.kind
                rec.num_messages = pending.num_messages
                rec.num_tools = pending.num_tools
                rec.max_tokens_requested = pending.max_tokens_requested
                rec.cold_start = pending.cold_start
                rec.model_load_ms = pending.model_load_ms

            rec.finish_reason = finish
            rec.truncated = finish == "length"
            if is_err:
                rec.error_type = finish
                rec.error_message = msg

            rec.prompt_tokens = prompt_tok
            rec.prompt_tokens_cached = cache_tok
            if prompt_tok > 0:
                rec.prompt_cache_hit_ratio = cache_tok / prompt_tok
            rec.eval_tokens = gen_tok
            rec.reasoning_tokens = reason_tok
            if reason_tok is not None and gen_tok > 0:
                rec.reasoning_ratio = reason_tok / gen_tok
            rec.total_tokens = prompt_tok + gen_tok
            rec.ttft_ms = ttft_ms
            rec.total_ms = total_ms
            rec.eval_tps = eval_tps
            if eval_tps is not None and eval_tps > 0:
                rec.eval_ms_per_token = 1000.0 / eval_tps
            if ttft_ms is not None:
                rec.prompt_eval_ms = ttft_ms
                uncached = max(0, prompt_tok - cache_tok)
                if uncached > 0 and ttft_ms > 0:
                    rec.prompt_ms_per_token = ttft_ms / uncached
                    rec.prompt_tps = uncached / (ttft_ms / 1000.0)
                rec.eval_ms = max(0.0, total_ms - ttft_ms)
            if pending is not None and pending.started_at_utc is not None:
                rec.wall_ms = max(0.0, (ts - pending.started_at_utc).total_seconds() * 1000.0)
                rec.overhead_ms = rec.wall_ms - total_ms
            else:
                rec.wall_ms = total_ms
            rec.context_tokens_end = prompt_tok + gen_tok
            if rec.n_ctx_slot and rec.n_ctx_slot > 0:
                rec.context_utilization = rec.context_tokens_end / rec.n_ctx_slot
            records.append(rec)

    return records
