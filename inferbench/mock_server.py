"""Deterministic local OpenAI-compatible SSE mock server for CI & offline testing."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any

from inferbench.parity import PARITY_SUITE


class MockInferenceConfig:
    def __init__(
        self,
        cold_ttft_ms: float = 40.0,
        warm_ttft_ms: float = 10.0,
        itl_ms: float = 4.0,
        corrupt_parity: bool = False,
        default_tokens: int = 16,
    ) -> None:
        self.cold_ttft_ms = cold_ttft_ms
        self.warm_ttft_ms = warm_ttft_ms
        self.itl_ms = itl_ms
        self.corrupt_parity = corrupt_parity
        self.default_tokens = default_tokens


class _MockServerState:
    def __init__(self, config: MockInferenceConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._seen_prefixes: set[str] = set()

    def is_warm_prefix(self, messages: list[dict[str, Any]]) -> bool:
        if not messages:
            return False
        first = messages[0]
        if first.get("role") != "system":
            return False
        key = str(first.get("content", ""))
        if len(key) < 40:
            return False
        with self._lock:
            if key in self._seen_prefixes:
                return True
            self._seen_prefixes.add(key)
            return False


def _match_parity_response(messages: list[dict[str, Any]], corrupt: bool) -> str | None:
    if not messages:
        return None
    user_text = " ".join(
        str(m.get("content", "")) for m in messages if m.get("role") == "user"
    )
    for case in PARITY_SUITE:
        case_user = " ".join(
            m["content"] for m in case.messages if m["role"] == "user"
        )
        if user_text.strip() == case_user.strip():
            if corrupt:
                return "CORRUPTED_QUANT_OUTPUT_999999"
            return case.canonical_reference_output
    return None


def _tokenize_chunks(text: str, max_chunks: int = 24) -> list[str]:
    if not text:
        return ["ok"]
    step = max(1, len(text) // max_chunks)
    return [text[i : i + step] for i in range(0, len(text), step)]


def make_handler(state: _MockServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"ok": True, "service": "inferbench-mock"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self.send_error(400, "Invalid JSON")
                return

            messages = payload.get("messages") or []
            model = payload.get("model") or "mock-llm"
            warm = state.is_warm_prefix(messages)
            ttft_s = (state.config.warm_ttft_ms if warm else state.config.cold_ttft_ms) / 1000.0
            itl_s = state.config.itl_ms / 1000.0

            parity_text = _match_parity_response(messages, state.config.corrupt_parity)
            if parity_text is not None:
                chunks = _tokenize_chunks(parity_text, max_chunks=8)
            else:
                chunks = [f"tok{i} " for i in range(state.config.default_tokens)]

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            time.sleep(ttft_s)
            for idx, piece in enumerate(chunks):
                if idx > 0 and itl_s > 0:
                    time.sleep(itl_s)
                frame = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": None,
                        }
                    ],
                }
                line = f"data: {json.dumps(frame, separators=(',', ':'))}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


class RunningMockServer:
    """Context manager running the deterministic SSE mock server on an ephemeral port."""

    def __init__(self, config: MockInferenceConfig | None = None, port: int = 0) -> None:
        self.config = config or MockInferenceConfig()
        self.port = port
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "RunningMockServer":
        state = _MockServerState(self.config)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", self.port), make_handler(state))
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
