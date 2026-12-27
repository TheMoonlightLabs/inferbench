"""Comprehensive unit & integration tests for InferBench."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from inferbench.matrix import format_matrix_markdown, run_matrix
from inferbench.mock_server import MockInferenceConfig, RunningMockServer
from inferbench.receipt import diff_receipts, format_diff_markdown, sign_receipt, verify_receipt_dict, verify_receipt_file
from inferbench.runner import parse_sse_content_from_line, run_benchmark


class TestInferBench(unittest.TestCase):
    def test_sse_line_parser(self) -> None:
        line = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n'
        content, done = parse_sse_content_from_line(line)
        self.assertEqual(content, "hello")
        self.assertFalse(done)

        content2, done2 = parse_sse_content_from_line(b"data: [DONE]\n")
        self.assertIsNone(content2)
        self.assertTrue(done2)

        content3, done3 = parse_sse_content_from_line(b"data: {broken_json\n")
        self.assertIsNone(content3)
        self.assertFalse(done3)

    def test_end_to_end_prefix_cache_pareto_and_parity_pass(self) -> None:
        cfg = MockInferenceConfig(cold_ttft_ms=45.0, warm_ttft_ms=8.0, itl_ms=2.0, corrupt_parity=False)
        with RunningMockServer(cfg) as srv:
            raw = run_benchmark(srv.base_url, "test-model", concurrency_levels=(1, 2), requests_per_level=2)
        receipt = sign_receipt(raw)

        self.assertEqual(receipt["status"], "OK")
        self.assertTrue(receipt["parity"]["passed"])
        self.assertEqual(receipt["parity"]["pass_rate"], 1.0)

        pc = receipt["prefix_cache"]
        self.assertGreater(pc["cold_ttft_ms"]["p50"], pc["warm_ttft_ms"]["p50"])
        self.assertGreater(pc["speedup_ratio"], 2.0)
        self.assertEqual(len(receipt["concurrency_sweep"]), 2)
        self.assertEqual(len(receipt["pareto_curve"]), 2)

        ok, msg = verify_receipt_dict(receipt)
        self.assertTrue(ok, msg)

    def test_parity_gate_fails_on_corrupted_output(self) -> None:
        cfg = MockInferenceConfig(cold_ttft_ms=10.0, warm_ttft_ms=5.0, itl_ms=1.0, corrupt_parity=True)
        with RunningMockServer(cfg) as srv:
            raw = run_benchmark(srv.base_url, "broken-quant", concurrency_levels=(1,), requests_per_level=1)
        receipt = sign_receipt(raw)
        self.assertEqual(receipt["status"], "OK")
        self.assertFalse(receipt["parity"]["passed"])
        self.assertEqual(receipt["parity"]["passed_cases"], 0)

    def test_receipt_tamper_detection(self) -> None:
        cfg = MockInferenceConfig(cold_ttft_ms=10.0, warm_ttft_ms=5.0, itl_ms=1.0)
        with RunningMockServer(cfg) as srv:
            receipt = sign_receipt(run_benchmark(srv.base_url, "m", concurrency_levels=(1,), requests_per_level=1))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "receipt.json"
            p.write_text(json.dumps(receipt), encoding="utf-8")
            ok, _, _ = verify_receipt_file(p)
            self.assertTrue(ok)

            receipt["parity"]["passed"] = False
            p.write_text(json.dumps(receipt), encoding="utf-8")
            ok2, msg2, _ = verify_receipt_file(p)
            self.assertFalse(ok2)
            self.assertIn("hash mismatch", msg2)

    def test_blocked_on_unreachable_endpoint(self) -> None:
        raw = run_benchmark("http://127.0.0.1:1", "unreachable-model", concurrency_levels=(1,), timeout_s=1.0)
        self.assertEqual(raw["status"], "BLOCKED")
        self.assertEqual(raw["concurrency_sweep"], [])
        self.assertIsNone(raw["prefix_cache"])

    def test_ci_regression_diff_pass_and_fail(self) -> None:
        cfg_fast = MockInferenceConfig(cold_ttft_ms=30.0, warm_ttft_ms=10.0, itl_ms=2.0)
        cfg_slow = MockInferenceConfig(cold_ttft_ms=60.0, warm_ttft_ms=40.0, itl_ms=10.0)
        with RunningMockServer(cfg_fast) as s1:
            base = sign_receipt(run_benchmark(s1.base_url, "m", concurrency_levels=(1,), requests_per_level=2))
        with RunningMockServer(cfg_slow) as s2:
            head_slow = sign_receipt(run_benchmark(s2.base_url, "m", concurrency_levels=(1,), requests_per_level=2))

        res_pass = diff_receipts(base, base, max_ttft_regression_pct=15.0, max_itl_regression_pct=15.0)
        self.assertTrue(res_pass["passed"])

        res_fail = diff_receipts(base, head_slow, max_ttft_regression_pct=15.0, max_itl_regression_pct=15.0)
        self.assertFalse(res_fail["passed"])
        self.assertTrue(any("warm TTFT" in f for f in res_fail["failures"]))
        md = format_diff_markdown(res_fail)
        self.assertIn("FAIL (REGRESSION)", md)

    def test_hmac_sha256_keyed_signing_and_verification(self) -> None:
        cfg = MockInferenceConfig(cold_ttft_ms=10.0, warm_ttft_ms=5.0, itl_ms=1.0)
        with RunningMockServer(cfg) as srv:
            raw = run_benchmark(srv.base_url, "m", concurrency_levels=(1,), requests_per_level=1)

        signed = sign_receipt(raw, signing_key="super-secret-ci-key", key_id="ci-v1")
        self.assertEqual(signed["signature_alg"], "hmac-sha256")
        self.assertEqual(signed["key_id"], "ci-v1")

        ok, msg = verify_receipt_dict(signed, signing_key="super-secret-ci-key", require_signature=True)
        self.assertTrue(ok, msg)

        ok_wrong, msg_wrong = verify_receipt_dict(signed, signing_key="wrong-key", require_signature=True)
        self.assertFalse(ok_wrong)
        self.assertIn("HMAC-SHA256", msg_wrong)

        unsigned = sign_receipt(raw)
        ok_req, msg_req = verify_receipt_dict(unsigned, require_signature=True)
        self.assertFalse(ok_req)
        self.assertIn("missing cryptographic signature", msg_req)

    def test_multi_backend_pareto_matrix_excludes_corrupt_quant(self) -> None:
        targets = [
            {"name": "fp16-baseline", "mock": True, "cold_ttft_ms": 30.0, "warm_ttft_ms": 12.0, "itl_ms": 5.0},
            {"name": "fp8-fast", "mock": True, "cold_ttft_ms": 25.0, "warm_ttft_ms": 6.0, "itl_ms": 2.0},
            {"name": "broken-int4", "mock": True, "cold_ttft_ms": 10.0, "warm_ttft_ms": 4.0, "itl_ms": 1.0, "corrupt_parity": True},
        ]
        res = run_matrix(targets, concurrency_levels=(1,), requests_per_level=1, signing_key="k1")
        by_name = {r["name"]: r for r in res["rows"]}
        self.assertTrue(by_name["fp8-fast"]["pareto_optimal"])
        self.assertFalse(by_name["broken-int4"]["parity_passed"])
        self.assertFalse(by_name["broken-int4"]["pareto_optimal"])
        md = format_matrix_markdown(res)
        self.assertIn("InferBench Multi-Backend Pareto Matrix", md)


if __name__ == "__main__":
    unittest.main()
