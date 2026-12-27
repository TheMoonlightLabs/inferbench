"""Canonical SHA-256 receipt signing, verification, and CI regression diffing."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any


def canonical_payload_bytes(receipt: dict[str, Any]) -> bytes:
    excluded = {"receipt_sha256", "signature", "signature_alg", "key_id"}
    body = {k: v for k, v in receipt.items() if k not in excluded}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_receipt(
    receipt: dict[str, Any],
    signing_key: str | None = None,
    key_id: str = "default",
) -> dict[str, Any]:
    """Attach canonical SHA-256 content digest and optional HMAC-SHA256 signature."""
    signed = dict(receipt)
    payload = canonical_payload_bytes(signed)
    signed["receipt_sha256"] = hashlib.sha256(payload).hexdigest()
    if signing_key:
        signed["signature_alg"] = "hmac-sha256"
        signed["key_id"] = key_id
        signed["signature"] = hmac.new(
            signing_key.encode("utf-8"), payload, hashlib.sha256
        ).hexdigest()
    return signed


def verify_receipt_dict(
    receipt: dict[str, Any],
    signing_key: str | None = None,
    require_signature: bool = False,
) -> tuple[bool, str]:
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False, "missing or malformed receipt_sha256"
    payload = canonical_payload_bytes(receipt)
    expected = hashlib.sha256(payload).hexdigest()
    if not hmac.compare_digest(claimed, expected):
        return False, f"hash mismatch: claimed={claimed[:12]}... expected={expected[:12]}..."

    sig = receipt.get("signature")
    if require_signature and not sig:
        return False, "missing cryptographic signature (--require-signature enabled)"
    if sig is not None:
        alg = receipt.get("signature_alg")
        if alg != "hmac-sha256":
            return False, f"unsupported signature_alg: {alg!r}"
        if signing_key:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"), payload, hashlib.sha256
            ).hexdigest()
            if not isinstance(sig, str) or not hmac.compare_digest(sig, expected_sig):
                return False, "HMAC-SHA256 signature verification failed"
    return True, "valid"


def verify_receipt_file(
    path: str | Path,
    signing_key: str | None = None,
    require_signature: bool = False,
) -> tuple[bool, str, dict[str, Any] | None]:
    p = Path(path)
    if not p.exists():
        return False, f"file not found: {p}", None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}", None
    ok, msg = verify_receipt_dict(data, signing_key=signing_key, require_signature=require_signature)
    return ok, msg, data


def diff_receipts(
    base: dict[str, Any],
    head: dict[str, Any],
    max_ttft_regression_pct: float = 15.0,
    max_itl_regression_pct: float = 15.0,
    require_parity: bool = True,
) -> dict[str, Any]:
    """Compare two signed receipts and return a CI regression verdict."""
    failures: list[str] = []

    ok_b, msg_b = verify_receipt_dict(base)
    if not ok_b:
        failures.append(f"base receipt invalid: {msg_b}")
    ok_h, msg_h = verify_receipt_dict(head)
    if not ok_h:
        failures.append(f"head receipt invalid: {msg_h}")

    if head.get("status") != "OK":
        failures.append(f"head status is {head.get('status')!r} (expected 'OK')")

    base_warm = (base.get("prefix_cache") or {}).get("warm_ttft_ms", {}).get("p50")
    head_warm = (head.get("prefix_cache") or {}).get("warm_ttft_ms", {}).get("p50")
    warm_delta_pct: float | None = None
    if isinstance(base_warm, (int, float)) and isinstance(head_warm, (int, float)) and base_warm > 0:
        warm_delta_pct = round(((head_warm - base_warm) / base_warm) * 100.0, 2)
        if warm_delta_pct > max_ttft_regression_pct:
            failures.append(
                f"warm TTFT p50 regressed by +{warm_delta_pct}% (limit +{max_ttft_regression_pct}%)"
            )

    base_sweep = base.get("concurrency_sweep") or []
    head_sweep = head.get("concurrency_sweep") or []
    base_itl = base_sweep[-1].get("itl_ms", {}).get("p95") if base_sweep else None
    head_itl = head_sweep[-1].get("itl_ms", {}).get("p95") if head_sweep else None
    itl_delta_pct: float | None = None
    if isinstance(base_itl, (int, float)) and isinstance(head_itl, (int, float)) and base_itl > 0:
        itl_delta_pct = round(((head_itl - base_itl) / base_itl) * 100.0, 2)
        if itl_delta_pct > max_itl_regression_pct:
            failures.append(
                f"ITL p95 regressed by +{itl_delta_pct}% (limit +{max_itl_regression_pct}%)"
            )

    head_parity = (head.get("parity") or {}).get("passed", False)
    if require_parity and not head_parity:
        failures.append("correctness parity gate FAILED on head receipt")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "metrics": {
            "base_warm_ttft_p50_ms": base_warm,
            "head_warm_ttft_p50_ms": head_warm,
            "warm_ttft_delta_pct": warm_delta_pct,
            "base_itl_p95_ms": base_itl,
            "head_itl_p95_ms": head_itl,
            "itl_p95_delta_pct": itl_delta_pct,
            "head_parity_passed": head_parity,
        },
    }


def format_diff_markdown(diff_result: dict[str, Any]) -> str:
    m = diff_result["metrics"]
    verdict = "PASS" if diff_result["passed"] else "FAIL (REGRESSION)"
    lines = [
        f"### InferBench CI Regression Gate: **{verdict}**",
        "",
        "| Metric | Base | Head | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Warm TTFT p50 (ms) | {m['base_warm_ttft_p50_ms']} | {m['head_warm_ttft_p50_ms']} | {m['warm_ttft_delta_pct']}% |",
        f"| ITL p95 (ms) | {m['base_itl_p95_ms']} | {m['head_itl_p95_ms']} | {m['itl_p95_delta_pct']}% |",
        f"| Parity Gate | — | {'PASS' if m['head_parity_passed'] else 'FAIL'} | — |",
    ]
    if diff_result["failures"]:
        lines.append("")
        lines.append("**Failures:**")
        for f in diff_result["failures"]:
            lines.append(f"- {f}")
    return "\n".join(lines)
