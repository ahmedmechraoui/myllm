import { NextResponse } from "next/server";
import { TRAIN_CURVE, CHECKPOINT_LOG } from "@/lib/llm-data";

export const runtime = "nodejs";

/**
 * GET /api/training
 * Returns illustrative training metrics + checkpoint log that mirror what
 * the real Trainer (myllm/training/trainer.py) would emit for the Small
 * config on Tiny Shakespeare.
 */
export async function GET() {
  const latest = TRAIN_CURVE[TRAIN_CURVE.length - 1];
  return NextResponse.json({
    config: "small",
    dataset: "tiny-shakespeare",
    device: "cuda (rtx3060)",
    dtype: "bfloat16",
    startedAt: "2025-01-12T09:14:00Z",
    elapsedSec: 820,
    currentStep: latest.step,
    totalSteps: 10000,
    progress: latest.step / 10000,
    tokensSeen: latest.step * 24 * 256,
    latest,
    metrics: TRAIN_CURVE,
    checkpoints: CHECKPOINT_LOG,
  });
}
