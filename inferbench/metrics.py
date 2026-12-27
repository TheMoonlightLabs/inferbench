"""Exact latency, throughput, goodput, and prefix-cache metrics for InferBench."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence


def _percentile_sorted(ordered: Sequence[float], pct: float) -> float:
    """Compute R-7 linear-interpolated percentile on an already-sorted non-empty sequence."""
    n = len(ordered)
    if n == 1:
        return ordered[0]

    rank = (pct / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * weight


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute an exact linear-interpolated percentile (R-7 quantile method).

    Args:
        values: Non-empty sequence of numeric observations.
        pct: Percentile in [0.0, 100.0].

    Returns:
        Interpolated percentile as float.
    """
    if not values:
        raise ValueError("Cannot compute percentile of an empty sequence.")
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"Percentile must be within [0, 100], got {pct}.")

    ordered = sorted(float(v) for v in values)
    return _percentile_sorted(ordered, pct)


def summarize_latencies(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return exact summary statistics (min, max, mean, p50, p95, p99) in ms."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
        }

    ordered = sorted(float(v) for v in values)
    total = sum(ordered)
    return {
        "count": len(ordered),
        "min": round(ordered[0], 3),
        "max": round(ordered[-1], 3),
        "mean": round(total / len(ordered), 3),
        "p50": round(_percentile_sorted(ordered, 50.0), 3),
        "p95": round(_percentile_sorted(ordered, 95.0), 3),
        "p99": round(_percentile_sorted(ordered, 99.0), 3),
    }


@dataclass(frozen=True)
class RequestMetrics:
    """Per-request streaming telemetry captured from an OpenAI-compatible SSE call."""

    ok: bool
    ttft_ms: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    total_latency_ms: float | None = None
    output_tokens: int = 0
    output_text: str = ""
    http_status: int | None = None
    error: str | None = None

    @property
    def mean_itl_ms(self) -> float | None:
        if not self.itl_ms:
            return 0.0 if (self.ok and self.output_tokens >= 1) else None
        return sum(self.itl_ms) / len(self.itl_ms)

    def meets_slo(self, ttft_slo_ms: float, itl_slo_ms: float) -> bool:
        """Return True iff the request succeeded and satisfied both TTFT and ITL SLOs."""
        if not self.ok or self.ttft_ms is None:
            return False
        if self.ttft_ms > ttft_slo_ms:
            return False
        mean_itl = self.mean_itl_ms
        if mean_itl is None:
            return False
        return mean_itl <= itl_slo_ms


def compute_throughput_tok_s(total_output_tokens: int, wall_time_s: float) -> float:
    """Compute aggregate output token throughput (tokens / second)."""
    if wall_time_s <= 0.0:
        raise ValueError("wall_time_s must be strictly positive.")
    return total_output_tokens / wall_time_s


def compute_goodput_pct(
    requests: Sequence[RequestMetrics],
    ttft_slo_ms: float,
    itl_slo_ms: float,
) -> float:
    """Percentage [0.0, 100.0] of requests satisfying both TTFT and ITL SLOs."""
    if not requests:
        return 0.0
    passed = sum(1 for req in requests if req.meets_slo(ttft_slo_ms, itl_slo_ms))
    return (passed / len(requests)) * 100.0


def prefix_cache_speedup(cold_ttft_ms: float, warm_ttft_ms: float) -> dict[str, float | None]:
    """Compute cold-vs-warm prefix-cache TTFT speedup ratio and percentage reduction."""
    if cold_ttft_ms <= 0.0 or warm_ttft_ms <= 0.0:
        return {
            "speedup_ratio": None,
            "ttft_reduction_pct": None,
        }
    speedup = cold_ttft_ms / warm_ttft_ms
    reduction_pct = ((cold_ttft_ms - warm_ttft_ms) / cold_ttft_ms) * 100.0
    return {
        "speedup_ratio": round(speedup, 3),
        "ttft_reduction_pct": round(reduction_pct, 2),
    }


def aggregate_concurrency_metrics(
    concurrency: int,
    requests: Sequence[RequestMetrics],
    wall_time_s: float,
    ttft_slo_ms: float,
    itl_slo_ms: float,
) -> dict[str, Any]:
    """Aggregate streaming request telemetry for one concurrency sweep point."""
    ok_requests = [r for r in requests if r.ok]
    err_requests = [r for r in requests if not r.ok]

    ttfts = [r.ttft_ms for r in ok_requests if r.ttft_ms is not None]
    itls = [val for r in ok_requests for val in r.itl_ms]
    totals = [r.total_latency_ms for r in ok_requests if r.total_latency_ms is not None]
    total_output_tokens = sum(r.output_tokens for r in ok_requests)

    throughput_tok_s = (
        round(compute_throughput_tok_s(total_output_tokens, wall_time_s), 3)
        if wall_time_s > 0.0 and ok_requests
        else 0.0
    )
    requests_per_s = (
        round(len(ok_requests) / wall_time_s, 3)
        if wall_time_s > 0.0 and ok_requests
        else 0.0
    )
    slo_met_count = sum(1 for r in requests if r.meets_slo(ttft_slo_ms, itl_slo_ms))
    goodput_pct = round((slo_met_count / len(requests)) * 100.0, 2) if requests else 0.0

    return {
        "concurrency": concurrency,
        "total_requests": len(requests),
        "success_count": len(ok_requests),
        "error_count": len(err_requests),
        "total_output_tokens": total_output_tokens,
        "wall_time_s": round(wall_time_s, 4),
        "throughput_tok_s": throughput_tok_s,
        "requests_per_s": requests_per_s,
        "goodput_pct": goodput_pct,
        "slo_met_count": slo_met_count,
        "slos": {
            "ttft_slo_ms": ttft_slo_ms,
            "itl_slo_ms": itl_slo_ms,
        },
        "ttft_ms": summarize_latencies(ttfts),
        "itl_ms": summarize_latencies(itls),
        "total_latency_ms": summarize_latencies(totals),
        "errors": [r.error for r in err_requests if r.error][:5],
    }


def build_pareto_curve(sweep_results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build Throughput-vs-ITL Pareto curve entries with Pareto-optimality annotations.

    A point A is Pareto-optimal (non-dominated) if no other point B achieves
    both higher-or-equal throughput_tok_s and lower-or-equal itl_p95_ms with
    at least one strict improvement.
    """
    points: list[dict[str, Any]] = []
    for entry in sweep_results:
        itl_p95 = entry.get("itl_ms", {}).get("p95")
        itl_p50 = entry.get("itl_ms", {}).get("p50")
        ttft_p50 = entry.get("ttft_ms", {}).get("p50")
        ttft_p95 = entry.get("ttft_ms", {}).get("p95")
        points.append(
            {
                "concurrency": entry["concurrency"],
                "throughput_tok_s": entry["throughput_tok_s"],
                "itl_p50_ms": itl_p50,
                "itl_p95_ms": itl_p95,
                "ttft_p50_ms": ttft_p50,
                "ttft_p95_ms": ttft_p95,
                "goodput_pct": entry["goodput_pct"],
                "is_pareto_optimal": False,
            }
        )

    for idx, pt in enumerate(points):
        if pt["itl_p95_ms"] is None or pt["throughput_tok_s"] <= 0:
            pt["is_pareto_optimal"] = False
            continue
        dominated = False
        for jdx, other in enumerate(points):
            if idx == jdx or other["itl_p95_ms"] is None or other["throughput_tok_s"] <= 0:
                continue
            ge_tput = other["throughput_tok_s"] >= pt["throughput_tok_s"]
            le_itl = other["itl_p95_ms"] <= pt["itl_p95_ms"]
            strict = (
                other["throughput_tok_s"] > pt["throughput_tok_s"]
                or other["itl_p95_ms"] < pt["itl_p95_ms"]
            )
            if ge_tput and le_itl and strict:
                dominated = True
                break
        pt["is_pareto_optimal"] = not dominated

    return points
