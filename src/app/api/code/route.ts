import { NextRequest, NextResponse } from "next/server";
import { readFile, readdir, stat } from "fs/promises";
import { join, relative, extname, dirname } from "path";
import { existsSync } from "fs";

export const runtime = "nodejs";

const ROOT = join(process.cwd(), "..", "myLLM");
// Fallback: the project may live next to the Next app.
const ROOT_FALLBACK = join(process.cwd(), "myLLM");

const ALLOWED_EXT = new Set([
  ".py", ".yaml", ".yml", ".md", ".txt", ".json", ".toml", ".cfg",
]);

const MAX_BYTES = 200_000; // ~200KB per file

type TreeNode = {
  name: string;
  path: string;
  type: "dir" | "file";
  size?: number;
  ext?: string;
  children?: TreeNode[];
};

/**
 * GET /api/code
 *   ?tree=1            -> returns the full file tree
 *   ?file=<relpath>    -> returns the contents of a single file
 *
 * Only reads files inside the myLLM project root and only with whitelisted
 * extensions, so this is safe to expose to the browser.
 */
export async function GET(req: NextRequest) {
  const { searchParams } = new URL(req.url);
  const wantTree = searchParams.get("tree") === "1";
  const file = searchParams.get("file");

  const root = existsSync(ROOT) ? ROOT : ROOT_FALLBACK;
  if (!existsSync(root)) {
    return NextResponse.json({ error: "myLLM project not found" }, { status: 404 });
  }

  if (wantTree) {
    const tree = await buildTree(root, root);
    return NextResponse.json({ root: "myLLM", tree });
  }

  if (file) {
    const abs = join(root, file);
    // prevent path traversal
    const rel = relative(root, abs);
    if (rel.startsWith("..") || rel.includes("\0")) {
      return NextResponse.json({ error: "forbidden path" }, { status: 403 });
    }
    if (!existsSync(abs)) {
      return NextResponse.json({ error: "not found" }, { status: 404 });
    }
    const st = await stat(abs);
    if (!st.isFile()) {
      return NextResponse.json({ error: "not a file" }, { status: 400 });
    }
    const ext = extname(abs).toLowerCase();
    if (!ALLOWED_EXT.has(ext)) {
      return NextResponse.json({ error: "extension not allowed" }, { status: 403 });
    }
    let content = "";
    try {
      const buf = await readFile(abs);
      content = buf.subarray(0, MAX_BYTES).toString("utf8");
    } catch {
      return NextResponse.json({ error: "read failed" }, { status: 500 });
    }
    return NextResponse.json({
      path: file,
      ext,
      size: st.size,
      truncated: st.size > MAX_BYTES,
      content,
    });
  }

  return NextResponse.json({ error: "use ?tree=1 or ?file=<path>" }, { status: 400 });
}

async function buildTree(dir: string, root: string): Promise<TreeNode[]> {
  let entries: string[];
  try {
    entries = await readdir(dir);
  } catch {
    return [];
  }
  const nodes: TreeNode[] = [];
  for (const name of entries) {
    if (name === "__pycache__" || name === ".git" || name === "node_modules" || name.startsWith(".")) {
      continue;
    }
    const abs = join(dir, name);
    const rel = relative(root, abs);
    const st = await stat(abs).catch(() => null);
    if (!st) continue;
    if (st.isDirectory()) {
      const children = await buildTree(abs, root);
      if (children.length === 0) continue;
      nodes.push({ name, path: rel, type: "dir", children });
    } else {
      const ext = extname(name).toLowerCase();
      if (!ALLOWED_EXT.has(ext)) continue;
      nodes.push({ name, path: rel, type: "file", size: st.size, ext });
    }
  }
  // dirs first, then files, both alphabetical
  nodes.sort((a, b) => {
    if (a.type !== b.type) return a.type === "dir" ? -1 : 1;
    return a.name.localeCompare(b.name);
  });
  return nodes;
}
