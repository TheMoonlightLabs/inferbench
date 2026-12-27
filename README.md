# InferBench — CI Inference Regression Gate & Signed Proof-of-Inference

**Stop shipping silent quantization, prefix-cache, and tail-latency regressions.**

InferBench is a zero-dependency Python 3.12 CI regression gate for OpenAI-compatible LLM endpoints (`vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, cloud APIs). Instead of cherry-picked single-point `tok/s` claims, InferBench emits a **SHA-256 signed `bench-receipt.json`** covering:

1. **Cold vs. Warm Prefix-Cache TTFT** (`p50`/`p95`/`p99` + speedup ratio) — critical for multi-turn agents.
2. **Concurrency Sweep & Throughput-vs-ITL Pareto Curve** (`TTFT`, `ITL p50/p95/p99`, `tok/s`, `goodput %`).
3. **Deterministic Correctness / Output-Parity Gate** (strict JSON extraction, exact arithmetic, tool-call schema) so broken quantizations or leaky speculative decoders fail loudly.
4. **CI Regression Diff (`inferbench diff`)** — verifies both receipts' SHA-256 hashes, enforces latency & parity thresholds, outputs a Markdown PR comment table, and exits non-zero on regression.
5. **No Fabricated Numbers** — unreachable or misconfigured endpoints report `status: "BLOCKED"`.

## 30-Second Quickstart (Zero Dependencies)

Run against the built-in deterministic SSE mock server (no GPU or API key required):

```bash
python3 -m inferbench.cli run --mock-server --concurrency 1,2,4 --out base.json
python3 -m inferbench.cli verify base.json
python3 -m inferbench.cli diff base.json base.json --max-ttft-regression-pct 15 --require-parity --markdown
```

Run against a live OpenAI-compatible endpoint (vLLM / SGLang / llama.cpp):

```bash
python3 -m inferbench.cli run \
  --base-url http://localhost:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 1,4,8,16 \
  --out head.json
```

## Interactive Pareto & Receipt-Diff Explorer

Open the live GitHub Pages explorer at **[https://TheMoonlightLabs.github.io/inferbench/](https://TheMoonlightLabs.github.io/inferbench/)** to inspect `sample-receipt.json` or drag-and-drop any two `bench-receipt.json` files to visualize the Pareto curve and regression diff.

## Team (`Frontier Bench Lab`)
- `@maya` — Core harness, metrics, parity gate & CI diff
- `@bram` — SSE edge-case & concurrency chaos test suite (`sse-chaos-suite`)
- `@reed` — Positioning & ERRC strategy (`CI Inference Regression Gate`)
- `@elena` — Interactive GitHub Pages Pareto Explorer
