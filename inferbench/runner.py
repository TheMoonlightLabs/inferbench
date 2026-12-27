"""Concurrent OpenAI-compatible SSE benchmark runner for InferBench."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import http.client
import json
import platform
import time
from typing import Any, Sequence
from urllib.parse import urlparse

from inferbench import __version__
from inferbench.metrics import (
    RequestMetrics,
    aggregate_concurrency_metrics,
    build_pareto_curve,
    prefix_cache_speedup,
    summarize_latencies,
)
from inferbench.parity import PARITY_SUITE, ParityCaseResult


SHARED_SYSTEM_PREFIX = (
    "You are an expert distributed ML systems engineer analyzing KV-cache memory layout, "
    "continuous batching schedulers, chunked prefill, and speculative decoding parity. "
    "Always provide concise, technically precise answers grounded in roofline analysis."
)


def parse_sse_content_from_line(raw_line: bytes) -> tuple[str | None, bool]:
    """Parse one SSE line. Returns (delta_text_or_none, is_done)."""
    line = raw_line.decode("utf-8", errors="replace").strip()
    if not line or not line.startswith("data:"):
        return None, False
    data = line[5:].strip()
    if data == "[DONE]":
        return None, True
    try:
        obj = json.loads(data)
    except json.JSONDecodeError:
        return None, False
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, False
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return None, False
    content = delta.get("content")
    if isinstance(content, str) and content:
        return content, False
    return None, False


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: Sequence[dict[str, str]],
    max_tokens: int = 64,
    api_key: str | None = None,
    timeout_s: float = 30.0,
) -> RequestMetrics:
    """Execute one streaming /v1/chat/completions request and capture TTFT/ITL."""
    parsed = urlparse(base_url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return RequestMetrics(ok=False, error=f"Invalid base_url: {base_url!r}")

    path_prefix = parsed.path.rstrip("/")
    target_path = f"{path_prefix}/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout_s)
    t_start = time.perf_counter()
    try:
        conn.request("POST", target_path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(256).decode("utf-8", errors="replace")
            return RequestMetrics(
                ok=False,
                http_status=resp.status,
                error=f"HTTP {resp.status}: {err_body.strip()}",
            )

        ttft_ms: float | None = None
        last_tok_t: float | None = None
        itls: list[float] = []
        pieces: list[str] = []

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            delta, is_done = parse_sse_content_from_line(raw_line)
            if delta is not None:
                now = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = (now - t_start) * 1000.0
                elif last_tok_t is not None:
                    itls.append((now - last_tok_t) * 1000.0)
                last_tok_t = now
                pieces.append(delta)
            if is_done:
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        if not pieces:
            return RequestMetrics(
                ok=False,
                http_status=resp.status,
                total_latency_ms=round(total_ms, 3),
                error="Empty SSE stream (0 tokens received)",
            )
        return RequestMetrics(
            ok=True,
            ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
            itl_ms=[round(x, 3) for x in itls],
            total_latency_ms=round(total_ms, 3),
            output_tokens=len(pieces),
            output_text="".join(pieces),
            http_status=resp.status,
        )
    except Exception as exc:
        return RequestMetrics(ok=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        conn.close()


def run_benchmark(
    base_url: str,
    model: str,
    concurrency_levels: Sequence[int] = (1, 2, 4),
    requests_per_level: int = 4,
    ttft_slo_ms: float = 500.0,
    itl_slo_ms: float = 50.0,
    api_key: str | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run cold/warm prefix-cache probe, concurrency sweep, and parity gate.

    Never fabricates numbers: if the endpoint is unreachable or all probes fail,
    returns status='BLOCKED' with explicit error diagnostics.
    """
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    config = {
        "base_url": base_url,
        "model": model,
        "concurrency_levels": list(concurrency_levels),
        "requests_per_level": requests_per_level,
        "ttft_slo_ms": ttft_slo_ms,
        "itl_slo_ms": itl_slo_ms,
    }
    env = {
        "inferbench_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }

    # 1. Cold vs Warm Prefix-Cache TTFT Probe
    cold_ttfts: list[float] = []
    warm_ttfts: list[float] = []
    probe_errors: list[str] = []

    cold_msg = [
        {"role": "system", "content": SHARED_SYSTEM_PREFIX},
        {"role": "user", "content": "Explain paged KV cache in one sentence."},
    ]
    cold_res = stream_chat_completion(base_url, model, cold_msg, max_tokens=24, api_key=api_key, timeout_s=timeout_s)
    if not cold_res.ok:
        return {
            "schema_version": "0.1.0",
            "status": "BLOCKED",
            "blocked_reason": cold_res.error or "Endpoint unreachable",
            "timestamp_utc": timestamp_utc,
            "config": config,
            "env": env,
            "prefix_cache": None,
            "concurrency_sweep": [],
            "pareto_curve": [],
            "parity": {"passed": False, "passed_cases": 0, "total_cases": len(PARITY_SUITE), "pass_rate": 0.0, "cases": []},
        }
    if cold_res.ttft_ms is not None:
        cold_ttfts.append(cold_res.ttft_ms)

    for turn in range(3):
        warm_msg = [
            {"role": "system", "content": SHARED_SYSTEM_PREFIX},
            {"role": "user", "content": f"Turn {turn + 1}: summarize continuous batching."},
        ]
        w_res = stream_chat_completion(base_url, model, warm_msg, max_tokens=24, api_key=api_key, timeout_s=timeout_s)
        if w_res.ok and w_res.ttft_ms is not None:
            warm_ttfts.append(w_res.ttft_ms)
        elif w_res.error:
            probe_errors.append(w_res.error)

    cold_summary = summarize_latencies(cold_ttfts)
    warm_summary = summarize_latencies(warm_ttfts)
    speedup = (
        prefix_cache_speedup(cold_summary["p50"], warm_summary["p50"])
        if cold_summary["p50"] and warm_summary["p50"]
        else {"speedup_ratio": None, "ttft_reduction_pct": None}
    )
    prefix_cache = {
        "cold_ttft_ms": cold_summary,
        "warm_ttft_ms": warm_summary,
        "speedup_ratio": speedup["speedup_ratio"],
        "ttft_reduction_pct": speedup["ttft_reduction_pct"],
        "errors": probe_errors,
    }

    # 2. Concurrency Sweep (Throughput vs ITL Pareto Curve)
    sweep_results: list[dict[str, Any]] = []
    for conc in concurrency_levels:
        n_reqs = max(conc, requests_per_level)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(
                    stream_chat_completion,
                    base_url,
                    model,
                    [{"role": "user", "content": f"Benchmark request {i} at concurrency {conc}."}],
                    32,
                    api_key,
                    timeout_s,
                )
                for i in range(n_reqs)
            ]
            reqs = [f.result() for f in futs]
        wall_s = max(time.perf_counter() - t0, 1e-6)
        agg = aggregate_concurrency_metrics(conc, reqs, wall_s, ttft_slo_ms, itl_slo_ms)
        agg["goodput_ratio"] = round(agg["goodput_pct"] / 100.0, 4)
        sweep_results.append(agg)

    pareto_curve = build_pareto_curve(sweep_results)

    # 3. Correctness / Output-Parity Gate
    parity_results: list[ParityCaseResult] = []
    for case in PARITY_SUITE:
        res = stream_chat_completion(
            base_url, model, case.messages, max_tokens=case.max_tokens, api_key=api_key, timeout_s=timeout_s
        )
        if not res.ok:
            parity_results.append(
                ParityCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    passed=False,
                    reason=f"request failed: {res.error}",
                    output_preview="",
                )
            )
            continue
        ok, reason = case.validator(res.output_text)
        parity_results.append(
            ParityCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=ok,
                reason=reason,
                output_preview=res.output_text[:120],
            )
        )

    passed_cases = sum(1 for r in parity_results if r.passed)
    total_cases = len(parity_results)
    parity = {
        "passed": passed_cases == total_cases and total_cases > 0,
        "passed_cases": passed_cases,
        "total_cases": total_cases,
        "pass_rate": round(passed_cases / total_cases, 4) if total_cases else 0.0,
        "cases": [r.to_dict() for r in parity_results],
    }

    return {
        "schema_version": "0.1.0",
        "status": "OK",
        "timestamp_utc": timestamp_utc,
        "config": config,
        "env": env,
        "prefix_cache": prefix_cache,
        "concurrency_sweep": sweep_results,
        "pareto_curve": pareto_curve,
        "parity": parity,
    }
