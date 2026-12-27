"""CLI entrypoint for InferBench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from inferbench.matrix import format_matrix_markdown, run_matrix
from inferbench.mock_server import MockInferenceConfig, RunningMockServer
from inferbench.receipt import (
    diff_receipts,
    format_diff_markdown,
    sign_receipt,
    verify_receipt_file,
)
from inferbench.runner import run_benchmark


def _parse_concurrency(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise argparse.ArgumentTypeError("concurrency must be positive comma-separated integers")
    return vals


def cmd_run(args: argparse.Namespace) -> int:
    conc = _parse_concurrency(args.concurrency)
    if args.mock_server:
        cfg = MockInferenceConfig(
            cold_ttft_ms=args.mock_cold_ttft_ms,
            warm_ttft_ms=args.mock_warm_ttft_ms,
            itl_ms=args.mock_itl_ms,
            corrupt_parity=args.mock_corrupt_parity,
        )
        with RunningMockServer(cfg) as srv:
            raw = run_benchmark(
                base_url=srv.base_url,
                model=args.model,
                concurrency_levels=conc,
                requests_per_level=args.requests_per_level,
                ttft_slo_ms=args.ttft_slo_ms,
                itl_slo_ms=args.itl_slo_ms,
            )
    else:
        if not args.base_url:
            print("error: --base-url is required unless --mock-server is set", file=sys.stderr)
            return 2
        raw = run_benchmark(
            base_url=args.base_url,
            model=args.model,
            concurrency_levels=conc,
            requests_per_level=args.requests_per_level,
            ttft_slo_ms=args.ttft_slo_ms,
            itl_slo_ms=args.itl_slo_ms,
            api_key=args.api_key,
        )

    receipt = sign_receipt(raw, signing_key=args.signing_key, key_id=args.key_id)
    out_text = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(out_text + "\n", encoding="utf-8")
        print(f"Wrote signed receipt to {out_path} (sha256={receipt['receipt_sha256'][:16]}...)")
    else:
        print(out_text)

    if receipt["status"] != "OK":
        return 1
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    ok, msg, data = verify_receipt_file(
        args.receipt,
        signing_key=args.signing_key,
        require_signature=args.require_signature,
    )
    if ok and data is not None:
        sig_note = f", sig={data['signature_alg']}" if data.get("signature") else ", digest-only"
        print(f"VALID: {args.receipt} (status={data.get('status')}, sha256={data['receipt_sha256'][:16]}...{sig_note})")
        return 0
    print(f"INVALID: {args.receipt} ({msg})", file=sys.stderr)
    return 1


def cmd_diff(args: argparse.Namespace) -> int:
    ok_b, msg_b, base = verify_receipt_file(args.base)
    ok_h, msg_h, head = verify_receipt_file(args.head)
    if base is None:
        print(f"ERROR loading base receipt: {msg_b}", file=sys.stderr)
        return 1
    if head is None:
        print(f"ERROR loading head receipt: {msg_h}", file=sys.stderr)
        return 1

    result = diff_receipts(
        base,
        head,
        max_ttft_regression_pct=args.max_ttft_regression_pct,
        max_itl_regression_pct=args.max_itl_regression_pct,
        require_parity=args.require_parity,
    )
    if args.markdown:
        print(format_diff_markdown(result))
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


def cmd_matrix(args: argparse.Namespace) -> int:
    conc = _parse_concurrency(args.concurrency)
    if args.mock_demo:
        targets = [
            {"name": "fp16-baseline", "mock": True, "cold_ttft_ms": 45.0, "warm_ttft_ms": 14.0, "itl_ms": 5.0},
            {"name": "fp8-prefix-cache", "mock": True, "cold_ttft_ms": 38.0, "warm_ttft_ms": 8.0, "itl_ms": 2.5},
            {"name": "broken-int4-quant", "mock": True, "cold_ttft_ms": 25.0, "warm_ttft_ms": 6.0, "itl_ms": 1.5, "corrupt_parity": True},
        ]
    else:
        if not args.config:
            print("error: --config is required unless --mock-demo is set", file=sys.stderr)
            return 2
        targets = json.loads(Path(args.config).read_text(encoding="utf-8"))

    res = run_matrix(
        targets,
        concurrency_levels=conc,
        requests_per_level=args.requests_per_level,
        signing_key=args.signing_key,
        key_id=args.key_id,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown:
        print(format_matrix_markdown(res))
    else:
        print(json.dumps(res["rows"], indent=2, sort_keys=True))
    return 0


def cmd_mock_server(args: argparse.Namespace) -> int:
    cfg = MockInferenceConfig(
        cold_ttft_ms=args.cold_ttft_ms,
        warm_ttft_ms=args.warm_ttft_ms,
        itl_ms=args.itl_ms,
        corrupt_parity=args.corrupt_parity,
    )
    with RunningMockServer(cfg, port=args.port) as srv:
        print(f"InferBench mock server listening on {srv.base_url} (Ctrl+C to stop)")
        try:
            while True:
                import time
                time.sleep(1.0)
        except KeyboardInterrupt:
            return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inferbench", description="CI Inference Regression Gate & Signed Proof-of-Inference")
    sub = p.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run prefix-cache, concurrency sweep, and parity gate")
    p_run.add_argument("--base-url", default="", help="OpenAI-compatible base URL (e.g. http://localhost:8000)")
    p_run.add_argument("--model", default="mock-llm", help="Model name")
    p_run.add_argument("--api-key", default=None, help="Optional Bearer token")
    p_run.add_argument("--concurrency", default="1,2,4", help="Comma-separated concurrency levels")
    p_run.add_argument("--requests-per-level", type=int, default=4)
    p_run.add_argument("--ttft-slo-ms", type=float, default=500.0)
    p_run.add_argument("--itl-slo-ms", type=float, default=50.0)
    p_run.add_argument("--mock-server", action="store_true", help="Run against built-in deterministic SSE mock server")
    p_run.add_argument("--mock-cold-ttft-ms", type=float, default=40.0)
    p_run.add_argument("--mock-warm-ttft-ms", type=float, default=10.0)
    p_run.add_argument("--mock-itl-ms", type=float, default=4.0)
    p_run.add_argument("--mock-corrupt-parity", action="store_true")
    p_run.add_argument("--out", default="", help="Output path for signed bench-receipt.json")
    p_run.add_argument("--signing-key", default=None, help="Optional HMAC-SHA256 signing secret")
    p_run.add_argument("--key-id", default="default", help="Key identifier for HMAC-SHA256 signature")
    p_run.set_defaults(func=cmd_run)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 digest & optional HMAC-SHA256 signature")
    p_ver.add_argument("receipt", help="Path to bench-receipt.json")
    p_ver.add_argument("--signing-key", default=None, help="HMAC-SHA256 key to verify signature")
    p_ver.add_argument("--require-signature", action="store_true", help="Fail if receipt has no keyed signature")
    p_ver.set_defaults(func=cmd_verify)

    p_diff = sub.add_parser("diff", help="CI regression gate comparing base vs head signed receipts")
    p_diff.add_argument("base", help="Base bench-receipt.json")
    p_diff.add_argument("head", help="Head bench-receipt.json")
    p_diff.add_argument("--max-ttft-regression-pct", type=float, default=15.0)
    p_diff.add_argument("--max-itl-regression-pct", type=float, default=15.0)
    p_diff.add_argument("--require-parity", action="store_true", default=True)
    p_diff.add_argument("--markdown", action="store_true", help="Emit Markdown PR comment table")
    p_diff.set_defaults(func=cmd_diff)

    p_mat = sub.add_parser("matrix", help="Benchmark multiple backends and compute Pareto Frontier Matrix")
    p_mat.add_argument("--config", default="", help="JSON array of backend targets")
    p_mat.add_argument("--mock-demo", action="store_true", help="Run built-in 3-backend FP16 vs FP8 vs broken-INT4 demo")
    p_mat.add_argument("--concurrency", default="1,2", help="Comma-separated concurrency levels")
    p_mat.add_argument("--requests-per-level", type=int, default=2)
    p_mat.add_argument("--signing-key", default=None)
    p_mat.add_argument("--key-id", default="default")
    p_mat.add_argument("--out", default="", help="Optional output JSON path for full matrix receipts")
    p_mat.add_argument("--markdown", action="store_true", help="Print Markdown leaderboard table")
    p_mat.set_defaults(func=cmd_matrix)

    p_srv = sub.add_parser("mock-server", help="Start standalone deterministic SSE mock server")
    p_srv.add_argument("--port", type=int, default=8089)
    p_srv.add_argument("--cold-ttft-ms", type=float, default=40.0)
    p_srv.add_argument("--warm-ttft-ms", type=float, default=10.0)
    p_srv.add_argument("--itl-ms", type=float, default=4.0)
    p_srv.add_argument("--corrupt-parity", action="store_true")
    p_srv.set_defaults(func=cmd_mock_server)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
