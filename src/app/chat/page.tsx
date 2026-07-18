import { SiteHeader } from "@/components/llm/site-header";
import { SiteFooter } from "@/components/llm/site-footer";
import { PlaygroundSection } from "@/components/llm/playground-section";

export const metadata = {
  title: "Chat with myLLM — myLLM Lab",
  description: "Live chat with myLLM, your from-scratch transformer. Streaming, sampling controls, memory and RAG.",
};

/**
 * /chat — dedicated full-page chat route.
 *
 * The landing page (/) documents the project; this page is the interactive
 * chatbot. Linked from the header "Chat" button and the hero CTA.
 */
export default function ChatPage() {
  return (
    <div className="flex min-h-screen flex-col">
      <SiteHeader />
      <main className="flex-1">
        <PlaygroundSection />
      </main>
      <SiteFooter />
    </div>
  );
}
