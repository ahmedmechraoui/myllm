import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const maxDuration = 30;

const TOKENIZER_PORT = 3500;

/**
 * Universal tokenizer proxy.
 *
 * GET  /api/tokenizer?action=health
 * GET  /api/tokenizer?action=vocab
 * GET  /api/tokenizer?action=specials
 * POST /api/tokenizer          { action: "encode"|"decode"|"train", ... }
 *
 * Forwards to the Python tokenizer mini-service on port 3500 via the Caddy
 * gateway using the XTransformPort query parameter.
 */
export async function GET(req: NextRequest) {
  const action = req.nextUrl.searchParams.get("action") || "health";
  return proxy(req, action);
}

export async function POST(req: NextRequest) {
  let action = "health";
  try {
    const body = await req.json();
    action = body.action || "health";
    return proxy(req, action, body);
  } catch {
    return NextResponse.json({ error: "invalid json body" }, { status: 400 });
  }
}

async function proxy(req: NextRequest, action: string, body?: unknown) {
  const map: Record<string, { path: string; method: string }> = {
    health: { path: "/health", method: "GET" },
    vocab: { path: "/vocab", method: "GET" },
    specials: { path: "/specials", method: "GET" },
    encode: { path: "/encode", method: "POST" },
    decode: { path: "/decode", method: "POST" },
    train: { path: "/train", method: "POST" },
  };
  const target = map[action];
  if (!target) {
    return NextResponse.json({ error: `unknown action: ${action}` }, { status: 400 });
  }
  try {
    // Route through the Caddy gateway on port 81 with XTransformPort so the
    // request is forwarded to the Python tokenizer mini-service (port 3500).
    const url = `http://localhost:81${target.path}?XTransformPort=${TOKENIZER_PORT}`;
    const init: RequestInit = {
      method: target.method,
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(20000),
    };
    if (target.method === "POST" && body) {
      const { action: _a, ...rest } = body as Record<string, unknown>;
      init.body = JSON.stringify(rest);
    }
    const upstream = await fetch(url, init);
    const text = await upstream.text();
    return new NextResponse(text, {
      status: upstream.status,
      headers: { "Content-Type": "application/json" },
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : "tokenizer service unavailable";
    return NextResponse.json(
      {
        error: msg,
        hint: "the tokenizer mini-service (port 3500) may not be running. Start it with: cd mini-services/tokenizer-service && python3 index.py",
      },
      { status: 502 }
    );
  }
}
