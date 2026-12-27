"""Deterministic Correctness / Output-Parity Gate for InferBench.

Ensures fast inference (quantization, speculative decoding, prefix caching, custom
kernels) never silently degrades structured JSON, arithmetic, or tool-call accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class ParityCase:
    """One deterministic correctness probe case."""

    case_id: str
    category: str
    messages: tuple[dict[str, str], ...]
    max_tokens: int
    expected_description: str
    canonical_reference_output: str
    validator: Callable[[str], tuple[bool, str | None]]

    def prompt_sha256(self) -> str:
        payload = json.dumps(list(self.messages), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ParityCaseResult:
    """Validation outcome for a single parity case."""

    case_id: str
    category: str
    passed: bool
    reason: str | None
    output_preview: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "passed": self.passed,
            "reason": self.reason,
            "output_preview": self.output_preview,
        }


def _strip_optional_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            inner = "\n".join(lines[1:-1]).strip()
            return inner
    return stripped


def _validate_strict_json_extraction(output_text: str) -> tuple[bool, str | None]:
    raw = output_text.strip()
    if not raw:
        return False, "empty output"
    if raw.startswith("```"):
        return False, "markdown code fences forbidden in strict JSON extraction"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc.msg} at pos {exc.pos}"

    expected = {
        "cluster": "us-west-h100",
        "gpu_count": 8,
        "kv_cache_gb": 312.5,
        "fp8_enabled": True,
    }
    if not isinstance(parsed, dict):
        return False, f"expected JSON object, got {type(parsed).__name__}"
    if set(parsed.keys()) != set(expected.keys()):
        return (
            False,
            f"key mismatch: expected {sorted(expected.keys())}, got {sorted(parsed.keys())}",
        )
    for key, exp_val in expected.items():
        actual = parsed.get(key)
        if type(actual) is not type(exp_val) or actual != exp_val:
            return (
                False,
                f"field '{key}' mismatch: expected {exp_val!r} ({type(exp_val).__name__}), "
                f"got {actual!r} ({type(actual).__name__})",
            )
    return True, None


def _validate_exact_arithmetic(output_text: str) -> tuple[bool, str | None]:
    raw = output_text.strip()
    if not raw:
        return False, "empty output"
    # Require an exact integer output without prose or wrong sign/digits.
    if not re.fullmatch(r"-?\d+", raw):
        return False, f"expected exact integer string '1050', got non-integer output {raw!r}"
    if int(raw) != 1050:
        return False, f"arithmetic mismatch: expected 1050, got {raw}"
    return True, None


def _validate_tool_call_format(output_text: str) -> tuple[bool, str | None]:
    raw = _strip_optional_code_fence(output_text)
    if not raw:
        return False, "empty output"
    if output_text.strip().startswith("```"):
        return False, "markdown code fences forbidden in deterministic tool-call output"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON tool call: {exc.msg} at pos {exc.pos}"

    if not isinstance(parsed, dict):
        return False, f"expected JSON object, got {type(parsed).__name__}"
    expected_top_keys = {"tool", "arguments"}
    if set(parsed.keys()) != expected_top_keys:
        return (
            False,
            f"top-level keys mismatch: expected {sorted(expected_top_keys)}, got {sorted(parsed.keys())}",
        )
    if parsed.get("tool") != "get_gpu_metrics":
        return False, f"unexpected tool name: expected 'get_gpu_metrics', got {parsed.get('tool')!r}"

    args = parsed.get("arguments")
    expected_args = {
        "node": "h100-04",
        "metric": "kv_cache_utilization",
        "window_sec": 60,
    }
    if not isinstance(args, dict):
        return False, f"'arguments' must be an object, got {type(args).__name__}"
    if set(args.keys()) != set(expected_args.keys()):
        return (
            False,
            f"argument keys mismatch: expected {sorted(expected_args.keys())}, got {sorted(args.keys())}",
        )
    for key, exp_val in expected_args.items():
        actual = args.get(key)
        if type(actual) is not type(exp_val) or actual != exp_val:
            return (
                False,
                f"argument '{key}' mismatch: expected {exp_val!r}, got {actual!r}",
            )
    return True, None


PARITY_SUITE: tuple[ParityCase, ...] = (
    ParityCase(
        case_id="strict_json_extraction",
        category="json_extraction",
        messages=(
            {
                "role": "system",
                "content": (
                    "You are a deterministic JSON extractor. Output ONLY a single raw JSON object "
                    "with no markdown code fences and no extra text."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Extract cluster (string), gpu_count (int), kv_cache_gb (float), and fp8_enabled (bool) "
                    "from this telemetry line into strict JSON:\n"
                    "Telemetry: cluster=us-west-h100 | gpus=8 | kv_cache=312.5GB | fp8=true"
                ),
            },
        ),
        max_tokens=96,
        expected_description='{"cluster":"us-west-h100","gpu_count":8,"kv_cache_gb":312.5,"fp8_enabled":true}',
        canonical_reference_output=(
            '{"cluster":"us-west-h100","gpu_count":8,"kv_cache_gb":312.5,"fp8_enabled":true}'
        ),
        validator=_validate_strict_json_extraction,
    ),
    ParityCase(
        case_id="exact_arithmetic",
        category="arithmetic",
        messages=(
            {
                "role": "system",
                "content": (
                    "You are an exact calculator. Reply with ONLY the final integer value and nothing else."
                ),
            },
            {
                "role": "user",
                "content": "Compute (37 * 24) + (19 * 13) - 85. Reply with ONLY the integer.",
            },
        ),
        max_tokens=24,
        expected_description="Exact integer 1050",
        canonical_reference_output="1050",
        validator=_validate_exact_arithmetic,
    ),
    ParityCase(
        case_id="deterministic_tool_call",
        category="tool_call_format",
        messages=(
            {
                "role": "system",
                "content": (
                    "You emit strict JSON tool calls with schema "
                    '{"tool": "<name>", "arguments": {...}}. No markdown fences, no commentary.'
                ),
            },
            {
                "role": "user",
                "content": (
                    "Call tool get_gpu_metrics for node h100-04, metric kv_cache_utilization, "
                    "window_sec 60."
                ),
            },
        ),
        max_tokens=96,
        expected_description=(
            '{"tool":"get_gpu_metrics","arguments":{"node":"h100-04",'
            '"metric":"kv_cache_utilization","window_sec":60}}'
        ),
        canonical_reference_output=(
            '{"tool":"get_gpu_metrics","arguments":{"node":"h100-04",'
            '"metric":"kv_cache_utilization","window_sec":60}}'
        ),
        validator=_validate_tool_call_format,
    ),
)

PARITY_CASES_BY_ID: dict[str, ParityCase] = {case.case_id: case for case in PARITY_SUITE}


def validate_parity_case(case: ParityCase, output_text: str) -> ParityCaseResult:
    """Validate a model output string against one deterministic parity case."""
    passed, reason = case.validator(output_text)
    preview = output_text.strip().replace("\n", "\\n")
    if len(preview) > 160:
        preview = preview[:157] + "..."
    return ParityCaseResult(
        case_id=case.case_id,
        category=case.category,
        passed=passed,
        reason=reason,
        output_preview=preview,
    )


def evaluate_parity_suite(
    outputs_by_id: dict[str, str],
    cases: Sequence[ParityCase] = PARITY_SUITE,
    min_pass_rate: float = 1.0,
) -> dict[str, Any]:
    """Evaluate all parity cases and return a structured pass/fail report."""
    case_results: list[ParityCaseResult] = []
    failure_reasons: list[str] = []

    for case in cases:
        if case.case_id not in outputs_by_id:
            result = ParityCaseResult(
                case_id=case.case_id,
                category=case.category,
                passed=False,
                reason="missing output for parity case",
                output_preview="",
            )
        else:
            result = validate_parity_case(case, outputs_by_id[case.case_id])
        case_results.append(result)
        if not result.passed:
            failure_reasons.append(f"{result.case_id}: {result.reason}")

    total_count = len(case_results)
    passed_count = sum(1 for r in case_results if r.passed)
    failed_count = total_count - passed_count
    pass_rate = (passed_count / total_count) if total_count > 0 else 0.0
    gate_passed = total_count > 0 and pass_rate >= min_pass_rate

    return {
        "passed": gate_passed,
        "min_pass_rate": min_pass_rate,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "total_count": total_count,
        "pass_rate": round(pass_rate, 4),
        "failure_reasons": failure_reasons,
        "cases": [r.to_dict() for r in case_results],
    }


def parity_suite_manifest(cases: Sequence[ParityCase] = PARITY_SUITE) -> list[dict[str, str]]:
    """Return deterministic metadata & prompt hashes for receipt provenance."""
    return [
        {
            "case_id": case.case_id,
            "category": case.category,
            "prompt_sha256": case.prompt_sha256(),
        }
        for case in cases
    ]
