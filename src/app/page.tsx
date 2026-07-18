import { SiteHeader } from "@/components/llm/site-header";
import { SiteFooter } from "@/components/llm/site-footer";
import { OverviewSection } from "@/components/llm/overview-section";
import { ArchitectureSection } from "@/components/llm/architecture-section";
import { ConfigsSection } from "@/components/llm/configs-section";
import { TokenizerSection } from "@/components/llm/tokenizer-section";
import { PlaygroundSection } from "@/components/llm/playground-section";
import { TrainingSection } from "@/components/llm/training-section";
import { CodeSection } from "@/components/llm/code-section";
import { EcosystemSection } from "@/components/llm/ecosystem-section";
import { RoadmapSection } from "@/components/llm/roadmap-section";

export default function Home() {
  return (
    <div className="flex min-h-screen flex-col">
      <SiteHeader />
      <main className="flex-1">
        <OverviewSection />
        <ArchitectureSection />
        <ConfigsSection />
        <TokenizerSection />
        <PlaygroundSection />
        <TrainingSection />
        <CodeSection />
        <EcosystemSection />
        <RoadmapSection />
      </main>
      <SiteFooter />
    </div>
  );
}
