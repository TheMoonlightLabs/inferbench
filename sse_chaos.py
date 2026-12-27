#!/usr/bin/env python3
"""
sse_chaos.py — SSE Edge-Case & Concurrency Stress-Test Suite for LLM Inference Endpoints.
Zero external dependencies (Python 3.12 stdlib only).
"""

import json
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class SSEFrameResult:
    case_name: str
    passed: bool
    detail: str


def parse_sse_stream(raw_chunks: List[bytes]) -> Dict[str, Any]:
    """Strict SSE parser that handles arbitrary chunk-boundary splits & malformed frames."""
    buf = b""
    events: List[Dict[str, Any]] = []
    malformed_frames = 0
    done_seen = False

    for chunk in raw_chunks:
        buf += chunk
        while b"\n\n" in buf:
            raw_event, buf = buf.split(b"\n\n", 1)
            for line in raw_event.decode("utf-8", errors="replace").splitlines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done_seen = True
                    continue
                try:
                    events.append(json.loads(payload))
                except json.JSONDecodeError:
                    malformed_frames += 1

    return {
        "events_parsed": len(events),
        "malformed_frames": malformed_frames,
        "done_seen": done_seen,
        "trailing_bytes": len(buf),
    }


def run_sse_edge_cases() -> List[SSEFrameResult]:
    results: List[SSEFrameResult] = []

    split_chunks = [
        b'data: {"choices":[{"delta":{"con',
        b'tent":"hello"}}]}\n\ndata: [DONE]\n\n',
    ]
    r1 = parse_sse_stream(split_chunks)
    results.append(
        SSEFrameResult(
            "mid_json_chunk_split",
            r1["events_parsed"] == 1 and r1["done_seen"] and r1["malformed_frames"] == 0,
            f"parsed={r1['events_parsed']}, done={r1['done_seen']}",
        )
    )

    bad_chunks = [
        b'data: {broken_json\n\ndata: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
    ]
    r2 = parse_sse_stream(bad_chunks)
    results.append(
        SSEFrameResult(
            "malformed_frame_resilience",
            r2["events_parsed"] == 1 and r2["malformed_frames"] == 1 and r2["done_seen"],
            f"parsed={r2['events_parsed']}, malformed={r2['malformed_frames']}",
        )
    )

    eof_chunks = [b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']
    r3 = parse_sse_stream(eof_chunks)
    results.append(
        SSEFrameResult(
            "premature_eof_detection",
            r3["events_parsed"] == 1 and not r3["done_seen"],
            f"parsed={r3['events_parsed']}, done={r3['done_seen']}",
        )
    )

    return results
