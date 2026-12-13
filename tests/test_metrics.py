"""Tests for metrics log parsers, model identity, redaction, overlaps, and Parquet export."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from llama_handler.cli import build_parser
from llama_handler.hardware import PROFILES, CpuInfo, detect_cpu_info
from llama_handler.metrics import (
    ContainerMeta,
    MetricRecord,
    build_config_snapshot,
    collect_metrics,
    compute_request_overlaps,
    extract_container_meta,
    filter_incremental_records,
    is_full_dump_file,
    make_output_filename,
    parse_llama_logs,
    parse_llama_uptime_s,
    parse_radiance_logs,
    parse_rfc3339_utc,
    redact_command,
    resolve_model_identity,
    save_config_snapshot,
    split_timestamped_line,
)

# ---------------------------------------------------------------------------
# Realistic fixtures from live llama.cpp and Radiance logs
# ---------------------------------------------------------------------------

LLAMA_SAMPLE_LOGS = [
    (
        "2026-12-13T16:00:00.000000000+01:00 0.00.393.243 I srv  server_run_r: starting server in "
        "router mode. models will be automatically loaded on-demand"
    ),
    (
        "2026-12-13T16:00:01.000000000+01:00 0.01.000.000 I srv          load: spawning server "
        "instance with name=unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M on port 57089"
    ),
    (
        "2026-12-13T16:00:01.000100000+01:00 0.01.000.100 I srv          load: spawning server "
        "instance with args:"
    ),
    "2026-12-13T16:00:01.000200000+01:00 0.01.000.200 I srv          load:   /app/llama-server",
    "2026-12-13T16:00:01.000300000+01:00 0.01.000.300 I srv          load:   --alias",
    (
        "2026-12-13T16:00:01.000400000+01:00 0.01.000.400 I srv          load:   "
        "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
    ),
    "2026-12-13T16:00:01.000500000+01:00 0.01.000.500 I srv          load:   --hf-repo",
    (
        "2026-12-13T16:00:01.000600000+01:00 0.01.000.600 I srv          load:   "
        "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
    ),
    "2026-12-13T16:00:01.000700000+01:00 0.01.000.700 I srv          load:   --spec-type",
    "2026-12-13T16:00:01.000800000+01:00 0.01.000.800 I srv          load:   draft-mtp",
    "2026-12-13T16:00:01.000900000+01:00 0.01.000.900 I srv          load:   --spec-draft-n-max",
    "2026-12-13T16:00:01.001000000+01:00 0.01.001.000 I srv          load:   2",
    "2026-12-13T16:00:01.001100000+01:00 0.01.001.100 I srv          load:   --batch-size",
    "2026-12-13T16:00:01.001200000+01:00 0.01.001.200 I srv          load:   2048",
    "2026-12-13T16:00:01.001300000+01:00 0.01.001.300 I srv          load:   --ubatch-size",
    "2026-12-13T16:00:01.001400000+01:00 0.01.001.400 I srv          load:   512",
    "2026-12-13T16:00:01.001500000+01:00 0.01.001.500 I srv          load:   --cache-type-k",
    "2026-12-13T16:00:01.001600000+01:00 0.01.001.600 I srv          load:   q8_0",
    "2026-12-13T16:00:01.001700000+01:00 0.01.001.700 I srv          load:   --cache-type-v",
    "2026-12-13T16:00:01.001800000+01:00 0.01.001.800 I srv          load:   q8_0",
    "2026-12-13T16:00:01.001900000+01:00 0.01.001.900 I srv          load:   --parallel",
    "2026-12-13T16:00:01.002000000+01:00 0.01.002.000 I srv          load:   4",
    (
        "2026-12-13T16:00:06.500000000+01:00 [57089] 0.05.500.000 I common_speculative_init_result: "
        "creating MTP draft context against the target model "
        "'/root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
        "85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/"
        "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'"
    ),
    (
        "2026-12-13T16:00:06.800000000+01:00 [57089] 0.05.800.000 I srv    load_model: initializing, "
        "n_slots = 4, n_ctx_slot = 65536, kv_unified = 'false'"
    ),
    "2026-12-13T16:00:07.000000000+01:00 [57089] 0.06.000.000 I srv  server_run_i: model loaded",
    # Solo cold-start request with 3s rolling ticks + draft acceptance
    (
        "2026-12-13T16:00:10.000000000+01:00 [57089] 0.09.000.000 I slot       select: id  0 | task "
        "-1 | selected slot by LCP similarity, f_sim_best = 0.988 (> 0.100 thold), f_keep = 1.000"
    ),
    (
        "2026-12-13T16:00:10.001000000+01:00 [57089] 0.09.001.000 I slot launch_slot_: id  0 | task "
        "100 | processing task, is_child = 0"
    ),
    (
        "2026-12-13T16:00:13.001000000+01:00 [57089] 0.12.001.000 I slot print_timing: id  0 | task "
        "100 | n_gen =    307, tg = 101.31 t/s, tg_3s = 101.64 t/s"
    ),
    (
        "2026-12-13T16:00:16.001000000+01:00 [57089] 0.15.001.000 I slot print_timing: id  0 | task "
        "100 | n_gen =    614, tg =  96.20 t/s, tg_3s =  93.60 t/s"
    ),
    (
        "2026-12-13T16:00:17.001000000+01:00 [57089] 0.16.001.000 I slot print_timing: id  0 | task "
        "100 | prompt eval time =     327.18 ms /   387 tokens (    0.85 ms per token,  1182.84 "
        "tokens per second)"
    ),
    (
        "2026-12-13T16:00:17.001100000+01:00 [57089] 0.16.001.100 I slot print_timing: id  0 | task "
        "100 |        eval time =    6500.00 ms /   650 tokens (   10.00 ms per token,   100.00 "
        "tokens per second)"
    ),
    (
        "2026-12-13T16:00:17.001200000+01:00 [57089] 0.16.001.200 I slot print_timing: id  0 | task "
        "100 |       total time =    6827.18 ms /  1037 tokens"
    ),
    (
        "2026-12-13T16:00:17.001300000+01:00 [57089] 0.16.001.300 I slot print_timing: id  0 | task "
        "100 |    graphs reused =      23652"
    ),
    (
        "2026-12-13T16:00:17.001400000+01:00 [57089] 0.16.001.400 I slot print_timing: id  0 | task "
        "100 |   graph reallocs =          1    /     2        (same size) / (changed size)"
    ),
    (
        "2026-12-13T16:00:17.001500000+01:00 [57089] 0.16.001.500 I slot print_timing: id  0 | task "
        "100 | draft acceptance = 0.67483 (  193 accepted /   286 generated), mean len =  2.35"
    ),
    (
        "2026-12-13T16:00:17.002000000+01:00 [57089] 0.16.002.000 I slot      release: id  0 | task "
        "100 | stop processing: n_tokens = 32768, truncated = 0"
    ),
    # Two overlapping parallel requests (slot 0 + slot 1)
    (
        "2026-12-13T16:01:00.000000000+01:00 [57089] 0.59.000.000 I slot       select: id  0 | task "
        "-1 | selected slot by LRU, n_tokens = 0, t_last = -1"
    ),
    (
        "2026-12-13T16:01:00.001000000+01:00 [57089] 0.59.001.000 I slot launch_slot_: id  0 | task "
        "200 | processing task, is_child = 0"
    ),
    (
        "2026-12-13T16:01:00.100000000+01:00 [57089] 0.59.100.000 I slot       select: id  1 | task "
        "-1 | selected slot by LRU, n_tokens = 0, t_last = -1"
    ),
    (
        "2026-12-13T16:01:00.101000000+01:00 [57089] 0.59.101.000 I slot launch_slot_: id  1 | task "
        "201 | processing task, is_child = 0"
    ),
    (
        "2026-12-13T16:01:01.000000000+01:00 [57089] 1.00.000.000 I slot print_timing: id  0 | task "
        "200 | prompt eval time =     100.00 ms /    20 tokens (    5.00 ms per token,   200.00 "
        "tokens per second)"
    ),
    (
        "2026-12-13T16:01:01.000100000+01:00 [57089] 1.00.000.100 I slot print_timing: id  0 | task "
        "200 |        eval time =     800.00 ms /    80 tokens (   10.00 ms per token,   100.00 "
        "tokens per second)"
    ),
    (
        "2026-12-13T16:01:01.000200000+01:00 [57089] 1.00.000.200 I slot print_timing: id  0 | task "
        "200 |       total time =     900.00 ms /   100 tokens"
    ),
    (
        "2026-12-13T16:01:01.001000000+01:00 [57089] 1.00.001.000 I slot      release: id  0 | task "
        "200 | stop processing: n_tokens = 100, truncated = 0"
    ),
    (
        "2026-12-13T16:01:01.200000000+01:00 [57089] 1.00.200.000 I slot print_timing: id  1 | task "
        "201 | prompt eval time =     120.00 ms /    24 tokens (    5.00 ms per token,   200.00 "
        "tokens per second)"
    ),
    (
        "2026-12-13T16:01:01.200100000+01:00 [57089] 1.00.200.100 I slot print_timing: id  1 | task "
        "201 |        eval time =     900.00 ms /    90 tokens (   10.00 ms per token,   100.00 "
        "tokens per second)"
    ),
    (
        "2026-12-13T16:01:01.200200000+01:00 [57089] 1.00.200.200 I slot print_timing: id  1 | task "
        "201 |       total time =    1020.00 ms /   114 tokens"
    ),
    (
        "2026-12-13T16:01:01.201000000+01:00 [57089] 1.00.201.000 I slot      release: id  1 | task "
        "201 | stop processing: n_tokens = 114, truncated = 1"
    ),
    # Aborted request (launched then released without print_timing)
    (
        "2026-12-13T16:02:00.000000000+01:00 [57089] 1.59.000.000 I slot launch_slot_: id  0 | task "
        "202 | processing task, is_child = 0"
    ),
    (
        "2026-12-13T16:02:00.500000000+01:00 [57089] 1.59.500.000 I slot      release: id  0 | task "
        "202 | stop processing: n_tokens = 10, truncated = 0"
    ),
    # HTTP 400 exception + torn interleaved E line
    (
        "2026-12-13T16:03:00.000000000+01:00 [57089] 2.59.000.000 W srv    operator(): got "
        'exception: {"error":{"code":400,"message":"bad '
        'reasoning_effort","type":"invalid_request_error"}}'
    ),
    (
        "202026-12-13T16:03:05.310069000+01:00 3.04.310.069 E srv    operator(): http client error: "
        "Failed to read connection"
    ),
]

RADIANCE_SAMPLE_LOGS = [
    "2026-12-13T18:15:31.500000000+01:00 I model qwen4-35b-a3b-iq4r: loading on card(s) 0",
    (
        "2026-12-13T18:15:32.000000000+01:00 I speculation: 'mtp' drafts 2 token(s) a step in 2 "
        "serial pass(es); prompt lookup fills in for any sequence it declines"
    ),
    (
        "2026-12-13T18:15:55.180052000+01:00 I   kv cache                           8.64 GiB a card: "
        "726488 tokens, 3.6 sessions at 200000"
    ),
    "2026-12-13T18:15:55.180100000+01:00 I   max-in-flight                      4",
    (
        "2026-12-13T18:15:55.195321000+01:00 I model qwen4-35b-a3b-iq4r: loaded on card(s) 0 in 23.7 "
        "s, holding 28.10 GiB a card (paging owner 1)"
    ),
    # Solo cold-start request
    (
        "2026-12-13T18:16:14.829522000+01:00 I req chatcmpl-aaa chat from 127.0.0.1:45954 "
        "model=qwen4-35b-a3b-iq4r msgs=1 tools=0 prompt=35 tok n=1 max_tokens=64"
    ),
    (
        "2026-12-13T18:16:15.464066000+01:00 I req chatcmpl-aaa done from 127.0.0.1:45954 "
        "finish=length prompt=35 (cache 0) gen=64 reason=61 ttft=0.33s 210.2 tok/s 0.63s"
    ),
    # Two parallel requests
    (
        "2026-12-13T18:16:15.467414000+01:00 I req chatcmpl-bbb chat from 127.0.0.1:45966 "
        "model=qwen4-35b-a3b-iq4r msgs=2 tools=3 prompt=100 tok n=1 max_tokens=80"
    ),
    (
        "2026-12-13T18:16:15.467480000+01:00 I req chatcmpl-ccc chat from 127.0.0.1:45972 "
        "model=qwen4-35b-a3b-iq4r msgs=1 tools=0 prompt=50 tok n=1 max_tokens=80"
    ),
    (
        "2026-12-13T18:16:15.971846000+01:00 I req chatcmpl-bbb done from 127.0.0.1:45966 "
        "finish=stop prompt=100 (cache 75) gen=80 reason=40 ttft=0.04s 169.0 tok/s 0.50s"
    ),
    (
        "2026-12-13T18:16:15.992752000+01:00 I req chatcmpl-ccc done from 127.0.0.1:45972 "
        "finish=length prompt=50 (cache 0) gen=80 reason=80 ttft=0.04s 161.8 tok/s 0.53s"
    ),
    # Error line
    "2026-12-13T18:17:00.000000000+01:00 E server: cannot bind 127.0.0.1:8080",
]


def _sample_meta(target: str = "llama-vulkan") -> ContainerMeta:
    if target == "radiance":
        return ContainerMeta(
            target="radiance",
            engine="radiance",
            backend="rocm",
            runtime="podman",
            container_name="radiance",
            container_id="rad-container-111",
            running=True,
            image="docker.io/stilldeadcode/radiance:latest",
            image_id="img-rad",
            image_digest="sha256:cd312e7a",
            engine_version="2.9.0",
            engine_revision="acd90986892f",
            create_command=[
                "podman",
                "run",
                "-d",
                "-e",
                "RADIANCE_API_KEY=supersecret",
                "--name",
                "radiance",
            ],
        )
    return ContainerMeta(
        target=target,
        engine="llama",
        backend="vulkan" if target == "llama-vulkan" else "rocm",
        runtime="podman",
        container_name=target,
        container_id="llama-container-222",
        running=True,
        image="ghcr.io/ggml-org/llama.cpp:server-vulkan",
        image_id="img-llama",
        image_digest="sha256:69f081dd",
        engine_version="b13024",
        engine_revision="2ed8d0971bdc",
        create_command=["podman", "run", "-d", "--name", target],
    )


def _sample_cpu() -> CpuInfo:
    return CpuInfo(
        model="AMD Ryzen 7 5700X 8-Core Processor",
        cores=8,
        threads=16,
        governor="powersave",
        epp="balance_performance",
    )


# ---------------------------------------------------------------------------
# Pure-Python unit tests (always run, even without pyarrow)
# ---------------------------------------------------------------------------


def test_parse_rfc3339_and_split_torn_line() -> None:
    dt = parse_rfc3339_utc("2026-12-13T16:08:35.034723999+01:00")
    assert dt == datetime(2026, 12, 13, 15, 8, 35, 34723, tzinfo=timezone.utc)
    assert parse_rfc3339_utc("2026-12-13T15:08:35Z") == datetime(2026, 12, 13, 15, 8, 35, tzinfo=timezone.utc)

    ts, body = split_timestamped_line(
        "202026-12-13T13:53:26.310069000+01:00 9788.32.559.941 E srv operator(): err"
    )
    assert ts == datetime(2026, 12, 13, 12, 53, 26, 310069, tzinfo=timezone.utc)
    assert body.startswith("9788.32.559.941 E srv")


def test_parse_llama_uptime_base60_rollover() -> None:
    t1 = parse_llama_uptime_s("9921.59.738.715")
    t2 = parse_llama_uptime_s("9922.02.741.347")
    assert t1 is not None and t2 is not None
    assert abs((t2 - t1) - 3.002632) < 1e-6


def test_resolve_model_identity_uri_and_blob_sha256(tmp_path: Path) -> None:
    sha = "e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76"
    repo_dir = tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-GGUF"
    blobs = repo_dir / "blobs"
    snap = repo_dir / "snapshots" / "85a51187d937d87d799be9a10fa30732ee31432c" / "UD-Q4_K_M"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    (blobs / sha).write_bytes(b"gguf")
    gguf_link = snap / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    os.symlink(f"../../../blobs/{sha}", gguf_link)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("85a51187d937d87d799be9a10fa30732ee31432c", encoding="utf-8")

    # 1. From container path hint
    ident = resolve_model_identity(
        "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        path_hint="/root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        hf_cache=tmp_path,
    )
    assert ident.model_uri == (
        "hf://unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c/"
        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    )
    assert ident.model_repo == "unsloth/Qwen4-35B-A3B-GGUF"
    assert ident.model_revision == "85a51187d937d87d799be9a10fa30732ee31432c"
    assert ident.model_file == "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    assert ident.model_format == "gguf"
    assert ident.model_quant == "UD-Q4_K_M"
    assert ident.model_blob_sha256 == sha

    # 2. Fallback from --hf-repo when log didn't print path
    ident2 = resolve_model_identity(
        "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        hf_repo_hint="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        hf_cache=tmp_path,
    )
    assert ident2.model_uri == ident.model_uri
    assert ident2.model_blob_sha256 == sha

    # 3. Local non-HF path never leaks home directories
    ident3 = resolve_model_identity("custom", path_hint="/tmp/secret-user-dir/my-model-Q4_K_M.gguf")
    assert ident3.model_uri == "file://my-model-Q4_K_M.gguf"
    assert ident3.model_quant == "Q4_K_M"


def test_redact_command_and_config_snapshot(tmp_path: Path) -> None:
    redacted = redact_command(
        ["podman", "run", "-e", "RADIANCE_API_KEY=topsecret", "-e", "RADIANCE_API_KEY", "--api-key", "abc"]
    )
    assert "RADIANCE_API_KEY=<REDACTED>" in redacted
    assert "RADIANCE_API_KEY" in redacted
    assert "topsecret" not in " ".join(redacted)
    assert "abc" not in " ".join(redacted)

    h1, snap1 = build_config_snapshot(
        meta=_sample_meta("radiance"),
        hardware=PROFILES["r9700"],
        cpu=_sample_cpu(),
        rendered_config_text="server:\n  api-key: rawsecret\n",
    )
    h2, _ = build_config_snapshot(
        meta=_sample_meta("radiance"),
        hardware=PROFILES["r9700"],
        cpu=_sample_cpu(),
        rendered_config_text="server:\n  api-key: rawsecret\n",
    )
    assert len(h1) == 12
    assert h1 == h2
    assert "rawsecret" not in json.dumps(snap1)
    assert "supersecret" not in json.dumps(snap1)

    p1 = save_config_snapshot(tmp_path, h1, snap1)
    assert p1 == tmp_path / "configs" / f"{h1}.yaml"
    assert p1.is_file()
    assert "AMD Ryzen 7 5700X" in p1.read_text(encoding="utf-8")


def test_parse_llama_logs_requests_parallel_and_errors() -> None:
    now = datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc)
    records, worker_args = parse_llama_logs(
        LLAMA_SAMPLE_LOGS,
        meta=_sample_meta("llama-vulkan"),
        collected_at_utc=now,
        hardware=PROFILES["r9700"],
        cpu=_sample_cpu(),
    )
    compute_request_overlaps(records)

    assert "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M" in worker_args
    reqs = [r for r in records if r.record_type == "request"]
    errs = [r for r in records if r.record_type == "error"]
    assert len(reqs) == 3
    assert len(errs) == 3  # aborted task 202 + HTTP 400 exception + torn E line

    # Request 1: cold start, LCP select, 3s variance, draft acceptance, graphs
    r1 = reqs[0]
    assert r1.request_id == "r1:w57089:t100"
    assert r1.cold_start is True
    assert r1.model_load_ms is not None and r1.model_load_ms > 5000
    assert r1.parallel_active is False
    assert r1.concurrent_requests_max == 1
    assert r1.overlapping_request_ids is None
    assert r1.slot_select_reason == "lcp"
    assert r1.slot_lcp_similarity == pytest.approx(0.988)
    assert r1.kv_cache_keep_ratio == pytest.approx(1.0)
    assert r1.tg_3s_min == pytest.approx(93.60)
    assert r1.tg_3s_max == pytest.approx(101.64)
    assert r1.tg_3s_samples == 2
    assert r1.draft_mechanism == "draft-mtp"
    assert r1.draft_n_max == 2
    assert r1.draft_tokens_accepted == 193
    assert r1.draft_tokens_generated == 286
    assert r1.draft_mean_accepted_len == pytest.approx(2.35)
    assert r1.graphs_reused == 23652
    assert r1.graph_reallocs_same == 1
    assert r1.graph_reallocs_changed == 2
    assert r1.context_tokens_end == 32768
    assert r1.context_utilization == pytest.approx(0.5)
    assert r1.overhead_ms is not None and r1.overhead_ms > 0
    assert r1.model_uri is not None and r1.model_uri.startswith("hf://unsloth/Qwen4-35B-A3B-GGUF@85a51187")
    assert r1.cpu_model == "AMD Ryzen 7 5700X 8-Core Processor"

    # Requests 2 & 3: overlapping parallel requests
    r2, r3 = reqs[1], reqs[2]
    assert r2.cold_start is False
    assert r2.parallel_active is True
    assert r2.concurrent_requests_max == 2
    assert r2.overlapping_request_ids == "r1:w57089:t201"
    assert r3.parallel_active is True
    assert r3.concurrent_requests_max == 2
    assert r3.overlapping_request_ids == "r1:w57089:t200"
    assert r3.truncated is True
    assert r3.finish_reason == "truncated"

    # Errors captured cleanly (including aborted slot & torn timestamp)
    err_types = {e.error_type for e in errs}
    assert {"aborted", "invalid_request_error", "srv.operator()"} <= err_types


def test_parse_radiance_logs_requests_parallel_and_errors() -> None:
    now = datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc)
    rad_doc = {
        "defaults": {"kv-cache-dtype": "i8"},
        "models": {
            "qwen4-35b-a3b-iq4r": {
                "model": (
                    "/models/models--davetha--Qwen4-35B-A3B-Radiance-IQ4R-V4/snapshots/"
                    "f661a889666224e7e02f352e8ccfa09fbb337a5a/qwen4-35b-a3b-iq4r-v4.rad"
                ),
                "max-model-len": 200000,
                "max-num-seqs": 4,
                "num-speculative-tokens": 2,
            }
        },
    }
    records = parse_radiance_logs(
        RADIANCE_SAMPLE_LOGS,
        meta=_sample_meta("radiance"),
        collected_at_utc=now,
        hardware=PROFILES["r9700"],
        cpu=_sample_cpu(),
        radiance_doc=rad_doc,
    )
    compute_request_overlaps(records)

    reqs = [r for r in records if r.record_type == "request"]
    errs = [r for r in records if r.record_type == "error"]
    assert len(reqs) == 3
    assert len(errs) == 1
    assert errs[0].error_message == "server: cannot bind 127.0.0.1:8080"

    r1, r2, r3 = reqs
    assert r1.request_id == "chatcmpl-aaa"
    assert r1.cold_start is True
    assert r1.model_load_ms == pytest.approx(23700.0)
    assert r1.parallel_active is False
    assert r1.concurrent_requests_max == 1
    assert r1.reasoning_tokens == 61
    assert r1.reasoning_ratio == pytest.approx(61 / 64)
    assert r1.eval_tps == pytest.approx(210.2)
    assert r1.ttft_ms == pytest.approx(330.0)
    assert r1.draft_mechanism == "mtp"
    assert r1.draft_n_max == 2
    assert r1.draft_tokens_generated is None
    assert r1.model_uri == (
        "hf://davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4@f661a889666224e7e02f352e8ccfa09fbb337a5a/"
        "qwen4-35b-a3b-iq4r-v4.rad"
    )
    assert r1.model_format == "rad"

    # Parallel pair
    assert r2.parallel_active is True
    assert r2.concurrent_requests_max == 2
    assert r2.overlapping_request_ids == "chatcmpl-ccc"
    assert r2.prompt_tokens_cached == 75
    assert r2.prompt_cache_hit_ratio == pytest.approx(0.75)
    assert r2.num_messages == 2
    assert r2.num_tools == 3
    assert r3.overlapping_request_ids == "chatcmpl-bbb"


def test_detect_cpu_info_mocked(tmp_path: Path) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nmodel name\t: Test Ryzen CPU\nphysical id\t: 0\ncore id\t: 0\ncpu cores\t: 2\n\n"
        "processor\t: 1\nmodel name\t: Test Ryzen CPU\nphysical id\t: 0\ncore id\t: 0\ncpu cores\t: 2\n\n"
        "processor\t: 2\nmodel name\t: Test Ryzen CPU\nphysical id\t: 0\ncore id\t: 1\ncpu cores\t: 2\n\n"
        "processor\t: 3\nmodel name\t: Test Ryzen CPU\nphysical id\t: 0\ncore id\t: 1\ncpu cores\t: 2\n",
        encoding="utf-8",
    )
    cpufreq = tmp_path / "cpufreq"
    cpufreq.mkdir()
    (cpufreq / "scaling_governor").write_text("powersave\n", encoding="utf-8")
    (cpufreq / "energy_performance_preference").write_text("balance_performance\n", encoding="utf-8")

    info = detect_cpu_info(cpuinfo=cpuinfo, cpufreq_root=cpufreq)
    assert info.model == "Test Ryzen CPU"
    assert info.cores == 2
    assert info.threads == 4
    assert info.governor == "powersave"
    assert info.epp == "balance_performance"


def test_filename_helpers_and_incremental_filter() -> None:
    now = datetime(2026, 12, 13, 18, 30, 0, tzinfo=timezone.utc)
    inc = make_output_filename(now, full=False)
    full = make_output_filename(now, full=True)
    assert inc == "inference_metrics_20261213T183000Z.parquet"
    assert full == "inference_metrics_full_20261213T183000Z.parquet"
    assert is_full_dump_file(Path(inc)) is False
    assert is_full_dump_file(Path(full)) is True

    t1 = datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 13, 18, 10, 0, tzinfo=timezone.utc)
    t_future = datetime(2026, 12, 13, 18, 31, 0, tzinfo=timezone.utc)
    recs = [
        MetricRecord(
            record_type="request", request_id="a", collected_at_utc=now, stopped_at_utc=t1, container_id="c1"
        ),
        MetricRecord(
            record_type="request", request_id="b", collected_at_utc=now, stopped_at_utc=t2, container_id="c1"
        ),
        MetricRecord(
            record_type="request",
            request_id="c",
            collected_at_utc=now,
            stopped_at_utc=t_future,
            container_id="c1",
        ),
    ]
    kept = filter_incremental_records(
        recs, collected_at_utc=now, watermarks={"c1": t1}, seen_keys={("c1", "a")}, full=False
    )
    assert [r.request_id for r in kept] == ["b"]

    kept_full = filter_incremental_records(
        recs, collected_at_utc=now, watermarks={"c1": t1}, seen_keys={("c1", "a")}, full=True
    )
    assert [r.request_id for r in kept_full] == ["a", "b"]


def test_extract_container_meta_oci_labels() -> None:
    info = {
        "Id": "abc123",
        "Image": "img999",
        "ImageName": "ghcr.io/ggml-org/llama.cpp:server-vulkan",
        "State": {"Running": True},
        "Config": {
            "CreateCommand": ["podman", "run", "-d", "--name", "llama-vulkan"],
            "Labels": {
                "org.opencontainers.image.version": "b13024",
                "org.opencontainers.image.revision": "2ed8d097",
            },
        },
    }
    meta = extract_container_meta(
        "llama-vulkan",
        info,
        runtime="podman",
        image_inspect_data={"RepoDigests": ["ghcr.io/ggml-org/llama.cpp@sha256:deadbeef"]},
    )
    assert meta.engine_version == "b13024"
    assert meta.engine_revision == "2ed8d097"
    assert meta.image_digest == "sha256:deadbeef"


def test_cli_metrics_parser() -> None:
    parser = build_parser()
    args = parser.parse_args(["metrics", "--full", "--out", "/tmp/m", "--json"])
    assert args.command == "metrics"
    assert args.target is None
    assert args.full is True
    assert args.out == "/tmp/m"
    assert args.json is True

    args2 = parser.parse_args(["metrics", "vulkan"])
    assert args2.target == "vulkan"
    assert args2.full is False


# ---------------------------------------------------------------------------
# PyArrow Parquet end-to-end tests (skipped cleanly when pyarrow isn't installed)
# ---------------------------------------------------------------------------


def test_collect_metrics_consolidated_incremental_and_full_dump(tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")

    infos: dict[str, dict[str, Any] | None] = {
        "llama-rocm": None,
        "llama-vulkan": {
            "Id": "cid-vulkan",
            "Image": "img-vk",
            "ImageName": "ghcr.io/ggml-org/llama.cpp:server-vulkan",
            "State": {"Running": True},
            "Config": {
                "CreateCommand": ["podman", "run", "-d", "--name", "llama-vulkan"],
                "Labels": {
                    "org.opencontainers.image.version": "b13024",
                    "org.opencontainers.image.revision": "rev1",
                },
            },
        },
        "radiance": {
            "Id": "cid-rad",
            "Image": "img-rad",
            "ImageName": "docker.io/stilldeadcode/radiance:latest",
            "State": {"Running": False},
            "Config": {
                "CreateCommand": ["podman", "run", "-d", "--name", "radiance"],
                "Labels": {
                    "org.opencontainers.image.version": "2.9.0",
                    "org.opencontainers.image.revision": "rev2",
                },
            },
        },
    }

    logs_by_container = {
        "llama-vulkan": list(LLAMA_SAMPLE_LOGS),
        "radiance": list(RADIANCE_SAMPLE_LOGS),
    }

    def fake_info(name: str) -> dict[str, Any] | None:
        return infos.get(name)

    def fake_logs(name: str, *, runtime: str | None = None) -> list[str]:
        return logs_by_container[name]

    t_run1 = datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc)
    with (
        patch("llama_handler.metrics.get_runtime", return_value="podman"),
        patch("llama_handler.metrics.container_info", side_effect=fake_info),
        patch("llama_handler.metrics.inspect_image_metadata", return_value={}),
        patch("llama_handler.metrics.fetch_container_logs", side_effect=fake_logs),
        patch("llama_handler.metrics.detect_hardware", return_value=PROFILES["r9700"]),
        patch("llama_handler.metrics.detect_cpu_info", return_value=_sample_cpu()),
    ):
        # 1. First incremental run collects BOTH llama-vulkan and radiance into ONE parquet file
        res1 = collect_metrics(metrics_dir=tmp_path, now_utc=t_run1)
        assert res1.output_path is not None
        assert res1.output_path.name == "inference_metrics_20261213T180000Z.parquet"
        assert res1.request_rows == 6  # 3 llama + 3 radiance
        assert res1.error_rows == 4  # 3 llama + 1 radiance
        assert res1.total_rows == 10
        assert len(res1.config_files) == 2

        tbl1 = pq.read_table(res1.output_path)
        assert tbl1.num_rows == 10
        assert set(tbl1.column("engine").to_pylist()) == {"llama", "radiance"}
        assert "hostname" not in tbl1.column_names
        assert b"llama_handler.config_snapshot" in tbl1.schema.metadata
        embedded = json.loads(tbl1.schema.metadata[b"llama_handler.config_snapshot"].decode("utf-8"))
        assert set(embedded.keys()) == set(tbl1.column("config_hash").to_pylist())

        # 2. Second incremental run with no new logs writes nothing
        t_run2 = datetime(2026, 12, 13, 18, 5, 0, tzinfo=timezone.utc)
        res2 = collect_metrics(metrics_dir=tmp_path, now_utc=t_run2)
        assert res2.output_path is None
        assert res2.total_rows == 0

        # 3. A --full dump captures everything into *_full_* filename
        t_full = datetime(2026, 12, 13, 18, 6, 0, tzinfo=timezone.utc)
        res_full = collect_metrics(metrics_dir=tmp_path, full=True, now_utc=t_full)
        assert res_full.output_path is not None
        assert res_full.output_path.name == "inference_metrics_full_20261213T180600Z.parquet"
        assert res_full.total_rows == 10

        # 4. Append 1 new request to radiance, verify incremental picks up ONLY that new request
        logs_by_container["radiance"].extend(
            [
                (
                    "2026-12-13T19:07:00.000000000+01:00 I req chatcmpl-ddd chat from "
                    "127.0.0.1:46000 model=qwen4-35b-a3b-iq4r msgs=1 tools=0 prompt=40 tok n=1 "
                    "max_tokens=32"
                ),
                (
                    "2026-12-13T19:07:00.250000000+01:00 I req chatcmpl-ddd done from "
                    "127.0.0.1:46000 finish=stop prompt=40 (cache 10) gen=32 reason=12 ttft=0.05s "
                    "160.0 tok/s 0.25s"
                ),
            ]
        )
        t_run3 = datetime(2026, 12, 13, 18, 10, 0, tzinfo=timezone.utc)
        res3 = collect_metrics(metrics_dir=tmp_path, now_utc=t_run3)
        assert res3.output_path is not None
        assert res3.total_rows == 1
        tbl3 = pq.read_table(res3.output_path)
        assert tbl3.column("request_id").to_pylist() == ["chatcmpl-ddd"]
        assert tbl3.column("prompt_tokens_cached").to_pylist() == [10]

        # 5. Verify --full dump file NEVER biases incremental watermarks:
        # Remove incremental files, keep ONLY the full dump, and confirm incremental collects full history!
        for p in tmp_path.glob("*.parquet"):
            if not is_full_dump_file(p):
                p.unlink()
        t_run4 = datetime(2026, 12, 13, 18, 15, 0, tzinfo=timezone.utc)
        res4 = collect_metrics(metrics_dir=tmp_path, now_utc=t_run4)
        assert res4.output_path is not None
        assert res4.total_rows == 11  # all 10 original + chatcmpl-ddd


def test_overlaps_touching_endpoints_and_three_way_concurrency() -> None:
    now = datetime(2026, 12, 13, 18, 0, 0, tzinfo=timezone.utc)
    t = lambda s: datetime(2026, 12, 13, 18, 0, s, tzinfo=timezone.utc)  # noqa: E731

    # Back-to-back touching endpoints [0..5] and [5..10] MUST NOT count as parallel
    back_to_back = [
        MetricRecord(
            record_type="request",
            request_id="r1",
            collected_at_utc=now,
            started_at_utc=t(0),
            stopped_at_utc=t(5),
        ),
        MetricRecord(
            record_type="request",
            request_id="r2",
            collected_at_utc=now,
            started_at_utc=t(5),
            stopped_at_utc=t(10),
        ),
    ]
    compute_request_overlaps(back_to_back)
    assert all(r.parallel_active is False and r.concurrent_requests_max == 1 for r in back_to_back)

    # 3-way overlap: r1=[0..10], r2=[2..8], r3=[4..6] -> peak 3 on all three
    triple = [
        MetricRecord(
            record_type="request",
            request_id="a",
            collected_at_utc=now,
            started_at_utc=t(0),
            stopped_at_utc=t(10),
        ),
        MetricRecord(
            record_type="request",
            request_id="b",
            collected_at_utc=now,
            started_at_utc=t(2),
            stopped_at_utc=t(8),
        ),
        MetricRecord(
            record_type="request",
            request_id="c",
            collected_at_utc=now,
            started_at_utc=t(4),
            stopped_at_utc=t(6),
        ),
    ]
    compute_request_overlaps(triple)
    assert [r.concurrent_requests_max for r in triple] == [3, 3, 3]
    assert triple[0].overlapping_request_ids == "b,c"


def test_radiance_completions_spec_off_and_corrupt_parquet_resilience(tmp_path: Path, capsys) -> None:
    from llama_handler.metrics import scan_existing_watermarks

    now = datetime(2026, 12, 13, 19, 0, 0, tzinfo=timezone.utc)
    logs = [
        "2026-12-13T18:00:00.000000000+01:00 I model plain-m: loading on card(s) 0",
        "2026-12-13T18:00:01.000000000+01:00 I speculation: off -- this container carries no draft head",
        (
            "2026-12-13T18:00:02.000000000+01:00 I req cmpl-1 completions from 127.0.0.1:50000 "
            "model=plain-m prompts=1 prompt=12 tok n=1 max_tokens=16"
        ),
        (
            "2026-12-13T18:00:02.500000000+01:00 I req cmpl-1 done from 127.0.0.1:50000 finish=stop "
            "prompt=12 (cache 0) gen=0 ttft=- 0.50s"
        ),
    ]
    recs = parse_radiance_logs(
        logs,
        meta=_sample_meta("radiance"),
        collected_at_utc=now,
        hardware=PROFILES["r9700"],
        cpu=_sample_cpu(),
    )
    assert len(recs) == 1
    assert recs[0].request_kind == "completions"
    assert recs[0].draft_mechanism == "none"
    assert recs[0].draft_n_max == 0
    assert recs[0].ttft_ms is None
    assert recs[0].eval_tps is None

    pytest.importorskip("pyarrow.parquet")
    (tmp_path / "inference_metrics_20261213T000000Z.parquet").write_bytes(b"not-a-parquet")
    wms, seen = scan_existing_watermarks(tmp_path)
    assert wms == {} and seen == set()
    assert "skipping unreadable parquet file" in capsys.readouterr().err
