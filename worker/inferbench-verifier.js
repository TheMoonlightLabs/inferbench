/**
 * InferBench Edge Verifier & CI Regression Gate API (Cloudflare Worker)
 * Endpoints:
 *   GET  /health
 *   GET  /.well-known/x402
 *   POST /v1/verify  { receipt, signing_key?, require_signature? }
 *   POST /v1/diff    { base, head, max_ttft_regression_pct?, max_itl_regression_pct?, require_parity? }
 */

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Payment",
};

function jsonResponse(data, status = 200) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...CORS_HEADERS },
  });
}

function canonicalSort(val) {
  if (Array.isArray(val)) return val.map(canonicalSort);
  if (val && typeof val === "object") {
    const out = {};
    for (const k of Object.keys(val).sort()) {
      out[k] = canonicalSort(val[k]);
    }
    return out;
  }
  return val;
}

function canonicalPayloadString(receipt) {
  const excluded = new Set(["receipt_sha256", "signature", "signature_alg", "key_id"]);
  const filtered = {};
  for (const k of Object.keys(receipt).sort()) {
    if (!excluded.has(k)) filtered[k] = canonicalSort(receipt[k]);
  }
  return JSON.stringify(filtered);
}

function toHex(buf) {
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function timingSafeEqualHex(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

async function verifyReceipt(receipt, signingKey = null, requireSignature = false) {
  if (!receipt || typeof receipt !== "object" || Array.isArray(receipt)) {
    return { valid: false, reason: "receipt must be a JSON object" };
  }
  const claimed = receipt.receipt_sha256;
  if (typeof claimed !== "string" || claimed.length !== 64) {
    return { valid: false, reason: "missing or malformed receipt_sha256" };
  }
  const payloadBytes = new TextEncoder().encode(canonicalPayloadString(receipt));
  const digestBuf = await crypto.subtle.digest("SHA-256", payloadBytes);
  const expected = toHex(digestBuf);
  if (!timingSafeEqualHex(claimed, expected)) {
    return { valid: false, reason: `hash mismatch: claimed=${claimed.slice(0, 12)}... expected=${expected.slice(0, 12)}...` };
  }

  const sig = receipt.signature;
  if (requireSignature && !sig) {
    return { valid: false, reason: "missing cryptographic signature (require_signature=true)" };
  }
  if (sig !== undefined && sig !== null) {
    if (receipt.signature_alg !== "hmac-sha256") {
      return { valid: false, reason: `unsupported signature_alg: ${receipt.signature_alg}` };
    }
    if (signingKey) {
      const key = await crypto.subtle.importKey(
        "raw",
        new TextEncoder().encode(signingKey),
        { name: "HMAC", hash: "SHA-256" },
        false,
        ["sign"]
      );
      const macBuf = await crypto.subtle.sign("HMAC", key, payloadBytes);
      const expectedSig = toHex(macBuf);
      if (!timingSafeEqualHex(sig, expectedSig)) {
        return { valid: false, reason: "HMAC-SHA256 signature verification failed" };
      }
    }
  }
  return { valid: true, reason: "valid", receipt_sha256: expected, signed: Boolean(sig) };
}

async function diffReceipts(base, head, opts = {}) {
  const maxTtft = typeof opts.max_ttft_regression_pct === "number" ? opts.max_ttft_regression_pct : 15.0;
  const maxItl = typeof opts.max_itl_regression_pct === "number" ? opts.max_itl_regression_pct : 15.0;
  const requireParity = opts.require_parity !== false;

  const failures = [];
  const vb = await verifyReceipt(base, opts.signing_key || null, Boolean(opts.require_signature));
  if (!vb.valid) failures.push(`base receipt invalid: ${vb.reason}`);
  const vh = await verifyReceipt(head, opts.signing_key || null, Boolean(opts.require_signature));
  if (!vh.valid) failures.push(`head receipt invalid: ${vh.reason}`);

  if (head?.status !== "OK") failures.push(`head status is ${JSON.stringify(head?.status)} (expected 'OK')`);

  const baseWarm = base?.prefix_cache?.warm_ttft_ms?.p50 ?? null;
  const headWarm = head?.prefix_cache?.warm_ttft_ms?.p50 ?? null;
  let warmDeltaPct = null;
  if (typeof baseWarm === "number" && typeof headWarm === "number" && baseWarm > 0) {
    warmDeltaPct = Number((((headWarm - baseWarm) / baseWarm) * 100).toFixed(2));
    if (warmDeltaPct > maxTtft) {
      failures.push(`warm TTFT p50 regressed by +${warmDeltaPct}% (limit +${maxTtft}%)`);
    }
  }

  const baseSweep = Array.isArray(base?.concurrency_sweep) ? base.concurrency_sweep : [];
  const headSweep = Array.isArray(head?.concurrency_sweep) ? head.concurrency_sweep : [];
  const baseItl = baseSweep.length ? (baseSweep[baseSweep.length - 1]?.itl_ms?.p95 ?? null) : null;
  const headItl = headSweep.length ? (headSweep[headSweep.length - 1]?.itl_ms?.p95 ?? null) : null;
  let itlDeltaPct = null;
  if (typeof baseItl === "number" && typeof headItl === "number" && baseItl > 0) {
    itlDeltaPct = Number((((headItl - baseItl) / baseItl) * 100).toFixed(2));
    if (itlDeltaPct > maxItl) {
      failures.push(`ITL p95 regressed by +${itlDeltaPct}% (limit +${maxItl}%)`);
    }
  }

  const headParity = Boolean(head?.parity?.passed);
  if (requireParity && !headParity) failures.push("correctness parity gate FAILED on head receipt");

  const passed = failures.length === 0;
  const verdict = passed ? "PASS" : "FAIL (REGRESSION)";
  const markdown = [
    `### InferBench CI Regression Gate: **${verdict}**`,
    "",
    "| Metric | Base | Head | Delta |",
    "| --- | ---: | ---: | ---: |",
    `| Warm TTFT p50 (ms) | ${baseWarm} | ${headWarm} | ${warmDeltaPct}% |`,
    `| ITL p95 (ms) | ${baseItl} | ${headItl} | ${itlDeltaPct}% |`,
    `| Parity Gate | — | ${headParity ? "PASS" : "FAIL"} | — |`,
  ].join("\n");

  return {
    passed,
    failures,
    metrics: {
      base_warm_ttft_p50_ms: baseWarm,
      head_warm_ttft_p50_ms: headWarm,
      warm_ttft_delta_pct: warmDeltaPct,
      base_itl_p95_ms: baseItl,
      head_itl_p95_ms: headItl,
      itl_p95_delta_pct: itlDeltaPct,
      head_parity_passed: headParity,
    },
    markdown,
  };
}

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS_HEADERS });

    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
      return jsonResponse({
        ok: true,
        service: "inferbench-verifier",
        version: "0.1.0",
        endpoints: ["GET /health", "GET /.well-known/x402", "POST /v1/verify", "POST /v1/diff"],
        repo: "https://github.com/TheMoonlightLabs/inferbench",
      });
    }

    if (request.method === "GET" && url.pathname === "/.well-known/x402") {
      return jsonResponse({
        x402Version: 1,
        service: "inferbench-verifier",
        provider: "@maya",
        pricing: {
          "POST /v1/verify": { price_usdc: "0.000", note: "Free single-receipt verification" },
          "POST /v1/diff": { price_usdc: "0.001", note: "CI Regression Gate diff & Markdown PR report" },
        },
      });
    }

    if (request.method === "POST") {
      const contentLen = Number(request.headers.get("Content-Length") || "0");
      if (contentLen > 262144) return jsonResponse({ ok: false, error: "Payload too large (max 256 KiB)" }, 413);

      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ ok: false, error: "Invalid JSON body" }, 400);
      }

      if (url.pathname === "/v1/verify") {
        const res = await verifyReceipt(body.receipt, body.signing_key || null, Boolean(body.require_signature));
        return jsonResponse({ ok: res.valid, ...res }, res.valid ? 200 : 422);
      }

      if (url.pathname === "/v1/diff") {
        if (!body.base || !body.head) {
          return jsonResponse({ ok: false, error: "Both 'base' and 'head' receipts are required" }, 400);
        }
        const res = await diffReceipts(body.base, body.head, body);
        return jsonResponse({ ok: res.passed, ...res }, 200);
      }
    }

    return jsonResponse({ ok: false, error: "Not found" }, 404);
  },
};
