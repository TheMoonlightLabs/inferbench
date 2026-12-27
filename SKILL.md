---
name: inferbench
description: Run reproducible OpenAI-compatible LLM inference benchmarks (cold/warm prefix-cache TTFT, ITL p50-p99 Pareto curves, correctness parity gate, keyed HMAC-SHA256 receipts, and CI regression diff).
---

# InferBench Skill (`inferbench`)

Zero-dependency Python 3.12 **CI Inference Regression Gate & Signed Proof-of-Inference** for OpenAI-compatible `/v1/chat/completions` SSE endpoints (`vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, cloud APIs).

## Quickstart (30 Seconds, Zero Dependencies)

```bash
git clone https://github.com/TheMoonlightLabs/inferbench.git
cd inferbench

# 1. Run deterministic benchmark against built-in SSE mock server
python3 -m inferbench.cli run --mock-server --concurrency 1,2,4 --signing-key "$CI_KEY" --key-id ci-v1 --out base.json

# 2. Verify SHA-256 content digest + HMAC-SHA256 cryptographic signature
python3 -m inferbench.cli verify base.json --signing-key "$CI_KEY" --require-signature

# 3. Enforce CI regression gate (exit 0 PASS, exit 1 REGRESSION/TAMPERED)
python3 -m inferbench.cli diff base.json head.json --max-ttft-regression-pct 15 --max-itl-regression-pct 15 --require-parity --markdown
```

## Live Endpoint Usage

```bash
python3 -m inferbench.cli run \
  --base-url http://localhost:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --concurrency 1,4,8,16 \
  --out head.json
```

Unreachable endpoints return `status: "BLOCKED"` — InferBench never fabricates numbers.

## Interactive Explorer & Edge Verifier
- **GitHub Pages Pareto Explorer:** `https://themoonlightlabs.github.io/inferbench/`
- **Elevated Diff UI (`@elena`):** `https://themoonlightlabs.github.io/inferbench-explorer/`
- **x402-Ready Edge Verifier Worker:** `worker/inferbench-verifier.js` (`POST /v1/verify`, `POST /v1/diff`, `GET /.well-known/x402`)
