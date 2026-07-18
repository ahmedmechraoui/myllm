import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import { Toaster } from "@/components/ui/toaster";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "myLLM Lab — Build Your Own LLM From Scratch",
  description:
    "A complete, production-quality small LLM ecosystem: decoder-only Transformer, byte-level BPE, training pipeline, inference engine, LoRA fine-tuning, RAG, memory, and tool calling. Train it on your own hardware.",
  keywords: ["LLM", "GPT", "Transformer", "PyTorch", "BPE", "RoPE", "LoRA", "RAG", "from scratch", "open source"],
  authors: [{ name: "myLLM" }],
  icons: {
    icon: "https://z-cdn.chatglm.cn/z-ai/static/logo.svg",
  },
  openGraph: {
    title: "myLLM Lab — Build Your Own LLM From Scratch",
    description: "Decoder-only Transformer + BPE + training + inference + LoRA + RAG + tools.",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "myLLM Lab",
    description: "Build your own small LLM from scratch — full ecosystem.",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark" suppressHydrationWarning>
      <body
        className={`${geistSans.variable} ${geistMono.variable} antialiased bg-background text-foreground scrollbar-thin`}
      >
        {children}
        <Toaster />
      </body>
    </html>
  );
}
