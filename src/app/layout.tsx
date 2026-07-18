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
  metadataBase: new URL("https://ahmedmechraoui.github.io"),
  title: "myLLM Lab — Build Your Own LLM From Scratch",
  description:
    "A complete, production-quality small LLM ecosystem by Ahmed Mechraoui: decoder-only Transformer, byte-level BPE, training pipeline, inference engine, LoRA fine-tuning, RAG, memory, and tool calling. Train it on your own hardware.",
  keywords: ["LLM", "GPT", "Transformer", "PyTorch", "BPE", "RoPE", "LoRA", "RAG", "from scratch", "open source"],
  authors: [{ name: "Ahmed Mechraoui", url: "https://github.com/ahmedmechraoui" }],
  creator: "Ahmed Mechraoui",
  publisher: "Ahmed Mechraoui",
  icons: {
    icon: [
      { url: "/favicon-32.png", sizes: "32x32", type: "image/png" },
      { url: "/favicon-16.png", sizes: "16x16", type: "image/png" },
    ],
    apple: "/apple-touch-icon.png",
  },
  manifest: "/site.webmanifest",
  openGraph: {
    title: "myLLM Lab — Build Your Own LLM From Scratch",
    description: "Decoder-only Transformer + BPE + training + inference + LoRA + RAG + tools. By Ahmed Mechraoui.",
    type: "website",
    images: [{ url: "/brand/logo.png", width: 1024, height: 1024, alt: "myLLM logo" }],
  },
  twitter: {
    card: "summary_large_image",
    title: "myLLM Lab",
    description: "Build your own small LLM from scratch — full ecosystem. By Ahmed Mechraoui.",
    images: ["/brand/logo.png"],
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
