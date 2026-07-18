import { NextRequest, NextResponse } from "next/server";
import ZAI from "z-ai-web-dev-sdk";

export const runtime = "nodejs";
export const maxDuration = 60;

/**
 * POST /api/chat
 * Streams a chat completion from the Z.ai LLM skill.
 *
 * The assistant is framed as the user's *own* trained small LLM ("myLLM")
 * living in a personal AI lab. The system prompt injects the live sampling
 * config and any retrieved RAG context / memory so the model behaves like the
 * ecosystem described in the Python project.
 *
 * Body:
 *   messages: { role: "user" | "assistant" | "system", content: string }[]
 *   temperature?: number   (0.0 - 2.0, default 0.8)
 *   top_p?: number         (0.0 - 1.0, default 0.9)
 *   max_tokens?: number    (default 512)
 *   useMemory?: boolean    (append a short-term memory note)
 *   useRag?: boolean       (append a retrieved knowledge note)
 *   ragQuery?: string      (the query used for RAG retrieval)
 *
 * Returns a text/plain stream of newline-delimited JSON chunks:
 *   {"delta":"..."} ... {"done":true}  |  {"error":"..."}
 */
export async function POST(req: NextRequest) {
  try {
    const body = await req.json().catch(() => ({}));
    const messages = Array.isArray(body.messages) ? body.messages : [];
    const temperature = clamp(Number(body.temperature ?? 0.8), 0, 2);
    const topP = clamp(Number(body.top_p ?? 0.9), 0, 1);
    const maxTokens = clamp(Number(body.max_tokens ?? 512), 16, 4096);
    const useMemory = Boolean(body.useMemory);
    const useRag = Boolean(body.useRag);
    const ragQuery = typeof body.ragQuery === "string" ? body.ragQuery.slice(0, 500) : "";

    if (messages.length === 0) {
      return NextResponse.json({ error: "messages is required" }, { status: 400 });
    }

    const zai = await ZAI.create();

    const systemBlocks: string[] = [
      "You are myLLM, a small decoder-only Transformer language model that the user trained themselves from scratch in their personal AI lab.",
      "You are running on their local hardware (Apple Silicon / NVIDIA GPU / CPU) as part of an open-source LLM ecosystem written in PyTorch.",
      "Architecture: decoder-only Transformer with RoPE positional embeddings, RMSNorm pre-norm, multi-head causal self-attention with a fused QKV projection and KV-cache, SwiGLU feed-forward blocks, and tied input/output embeddings.",
      "You have a personal-assistant ecosystem: a two-tier memory system (short-term window + long-term sqlite store), a local RAG knowledge base, a tool-calling registry, and a plugin architecture.",
      "Stay in character: concise, technical but friendly, and proud to be a from-scratch model. When the user asks about your internals, explain them clearly. You may use markdown.",
      `Live sampling config: temperature=${temperature}, top_p=${topP}, max_tokens=${maxTokens}.`,
    ];

    if (useMemory) {
      systemBlocks.push(
        "[short-term memory] The user previously discussed: building a GPT-style transformer from scratch, training on Tiny Shakespeare, LoRA fine-tuning, and running inference on Apple Silicon with MPS."
      );
    }

    if (useRag && ragQuery.trim()) {
      systemBlocks.push(
        `[retrieved knowledge base] Top chunks for "${ragQuery}":\n` +
          "1. (myllm/model/attention.py) Multi-head causal self-attention uses a fused QKV projection. Rotary embeddings are applied to Q and K. The causal mask is baked into SDPA for the fast path.\n" +
          "2. (myllm/training/trainer.py) The trainer uses AdamW with a cosine learning-rate schedule and linear warmup. Mixed precision is enabled via torch.amp.autocast; bf16 is preferred on MPS/CUDA.\n" +
          "3. (myllm/finetune/lora.py) LoRA injects low-rank A/B matrices into nn.Linear weights. Only A and B are trained; the base weight is frozen. Adapters can be merged for inference with W' = W + B·A."
      );
    }

    const fullMessages = [
      { role: "assistant" as const, content: systemBlocks.join("\n\n") },
      ...messages
        .filter((m: { role?: string; content?: string }) => m && typeof m.content === "string")
        .slice(-20)
        .map((m: { role?: string; content?: string }) => ({
          role: m.role === "assistant" ? "assistant" : "user",
          content: m.content as string,
        })),
    ];

    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      async start(controller) {
        const abort = new AbortController();
        const onAbort = () => abort.abort();
        req.signal.addEventListener("abort", onAbort, { once: true });

        try {
          const completion = await zai.chat.completions.create(
            {
              messages: fullMessages,
              thinking: { type: "disabled" },
            },
            { signal: abort.signal }
          );

          const content = completion?.choices?.[0]?.message?.content ?? "";
          const tokens = chunkContent(content, Math.max(2, Math.floor(maxTokens / 60)));
          for (const tok of tokens) {
            controller.enqueue(encoder.encode(JSON.stringify({ delta: tok }) + "\n\n"));
            await sleep(18);
          }
          controller.enqueue(encoder.encode(JSON.stringify({ done: true }) + "\n\n"));
        } catch (err) {
          const msg = err instanceof Error ? err.message : "stream error";
          controller.enqueue(encoder.encode(JSON.stringify({ error: msg }) + "\n\n"));
        } finally {
          controller.close();
        }
      },
    });

    return new Response(stream, {
      headers: {
        "Content-Type": "text/plain; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        "X-Accel-Buffering": "no",
      },
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : "internal error";
    return NextResponse.json({ error: msg }, { status: 500 });
  }
}

function clamp(v: number, lo: number, hi: number) {
  return Math.max(lo, Math.min(hi, isNaN(v) ? lo : v));
}

function sleep(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}

/** Split content into pseudo-tokens for a streaming feel. */
function chunkContent(text: string, size: number): string[] {
  const out: string[] = [];
  let buf = "";
  for (const ch of text) {
    buf += ch;
    if (buf.length >= size || ch === " " || ch === "\n") {
      out.push(buf);
      buf = "";
    }
  }
  if (buf) out.push(buf);
  return out;
}
