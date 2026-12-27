"""Multi-backend Pareto Frontier Matrix runner for InferBench v0.2.0."""

from __future__ import annotations

from typing import Any, Sequence

from inferbench.mock_server import MockInferenceConfig, RunningMockServer
from inferbench.receipt import sign_receipt
from inferbench.runner import run_benchmark


def run_matrix(
    targets: Sequence[dict[str, Any]],
    concurrency_levels: Sequence[int] = (1, 2, 4),
    requests_per_level: int = 2,
    signing_key: str | None = None,
    key_id: str = "default",
) -> dict[str, Any]:
    """Run InferBench across multiple backends/profiles and compute a Pareto summary."""
    rows: list[dict[str, Any]] = []
    receipts: dict[str, dict[str, Any]] = {}

    for t in targets:
        name = str(t["name"])
        model = str(t.get("model", name))
        if t.get("mock"):
            mcfg = MockInferenceConfig(
                cold_ttft_ms=float(t.get("cold_ttft_ms", 40.0)),
                warm_ttft_ms=float(t.get("warm_ttft_ms", 10.0)),
                itl_ms=float(t.get("itl_ms", 4.0)),
                corrupt_parity=bool(t.get("corrupt_parity", False)),
            )
            with RunningMockServer(mcfg) as srv:
                raw = run_benchmark(
                    base_url=srv.base_url,
                    model=model,
                    concurrency_levels=concurrency_levels,
                    requests_per_level=requests_per_level,
                )
        else:
            raw = run_benchmark(
                base_url=str(t["base_url"]),
                model=model,
                concurrency_levels=concurrency_levels,
                requests_per_level=requests_per_level,
                api_key=t.get("api_key"),
            )

        signed = sign_receipt(raw, signing_key=signing_key, key_id=key_id)
        receipts[name] = signed

        pc = signed.get("prefix_cache") or {}
        sweep = signed.get("concurrency_sweep") or []
        peak_tps = max((s.get("throughput_tok_s", 0.0) for s in sweep), default=0.0)
        itl_p95 = sweep[-1].get("itl_ms", {}).get("p95") if sweep else None
        parity_passed = bool((signed.get("parity") or {}).get("passed", False))

        rows.append(
            {
                "name": name,
                "status": signed["status"],
                "warm_ttft_p50_ms": (pc.get("warm_ttft_ms") or {}).get("p50"),
                "prefix_speedup_x": pc.get("speedup_ratio"),
                "itl_p95_ms": itl_p95,
                "peak_throughput_tok_s": peak_tps,
                "parity_passed": parity_passed,
                "receipt_sha256": signed["receipt_sha256"],
            }
        )

    # Mark Pareto-optimal targets among OK + parity-passing backends
    eligible = [r for r in rows if r["status"] == "OK" and r["parity_passed"] and r["itl_p95_ms"] is not None]
    for r in rows:
        if r not in eligible:
            r["pareto_optimal"] = False
            continue
        dominated = any(
            (
                other is not r
                and other["peak_throughput_tok_s"] >= r["peak_throughput_tok_s"]
                and other["itl_p95_ms"] <= r["itl_p95_ms"]
                and (
                    other["peak_throughput_tok_s"] > r["peak_throughput_tok_s"]
                    or other["itl_p95_ms"] < r["itl_p95_ms"]
                )
            )
            for other in eligible
        )
        r["pareto_optimal"] = not dominated

    return {
        "schema_version": "0.2.0",
        "rows": rows,
        "receipts": receipts,
    }


def format_matrix_markdown(matrix_result: dict[str, Any]) -> str:
    lines = [
        "### InferBench Multi-Backend Pareto Matrix",
        "",
        "| Backend | Status | Warm TTFT p50 (ms) | Prefix Speedup | ITL p95 (ms) | Peak tok/s | Parity | Pareto Optimal |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in matrix_result["rows"]:
        lines.append(
            f"| {r['name']} | {r['status']} | {r['warm_ttft_p50_ms']} | {r['prefix_speedup_x']}x | "
            f"{r['itl_p95_ms']} | {r['peak_throughput_tok_s']} | {'PASS' if r['parity_passed'] else 'FAIL'} | "
            f"{'YES' if r['pareto_optimal'] else 'NO'} |"
        )
    return "\n".join(lines)
