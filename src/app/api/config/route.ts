import { NextResponse } from "next/server";
import { MODEL_CONFIGS, ARCH_COMPONENTS, ECOSYSTEM, HARDWARE_TIERS, ROADMAP } from "@/lib/llm-data";

export const runtime = "nodejs";

/** GET /api/config — static catalog of model configs / architecture / ecosystem. */
export async function GET() {
  return NextResponse.json({
    models: MODEL_CONFIGS,
    components: ARCH_COMPONENTS,
    ecosystem: ECOSYSTEM,
    hardware: HARDWARE_TIERS,
    roadmap: ROADMAP,
  });
}
