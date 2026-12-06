/**
 * Dev-server glue for `npm run dev`: find the running `wb serve` for a model file through its
 * `.wb/server.json` (see src/wb/discovery.py), proxy /api to it and put its session token into
 * index.html, exactly where the Python server puts it in a production build.
 */
import fs from "node:fs";
import path from "node:path";
import type { Plugin } from "vite";

export const TOKEN_PLACEHOLDER = "__WB_TOKEN__";

export interface Discovery {
  url: string;
  pid: number;
  token: string | null;
  file: string;
  started: string;
}

/** The model file the dev server talks about: $WB_MODEL, else model.py where npm was run. */
export function modelFile(env: NodeJS.ProcessEnv = process.env): string {
  if (env.WB_MODEL) return path.resolve(env.WB_MODEL);
  return path.resolve(env.INIT_CWD ?? process.cwd(), "model.py");
}

export function readDiscovery(model: string): Discovery | null {
  try {
    const info = JSON.parse(fs.readFileSync(path.join(path.dirname(model), ".wb", "server.json"), "utf8"));
    return info && typeof info.url === "string" ? (info as Discovery) : null;
  } catch {
    return null;
  }
}

export function escapeHtml(text: string): string {
  return text.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

/** Proxy target: $WB_URL, else the discovery file's url, else wb serve's default address. */
export function serverUrl(model: string, env: NodeJS.ProcessEnv = process.env): string {
  return env.WB_URL ?? readDiscovery(model)?.url ?? "http://127.0.0.1:8765";
}

export function wbDev(model: string): Plugin {
  return {
    name: "wb-dev-token",
    apply: "serve",
    transformIndexHtml(html) {
      // Read on every page load, so restarting `wb serve` (a new token) needs only a reload.
      const token = process.env.WB_TOKEN ?? readDiscovery(model)?.token ?? "";
      if (!token) {
        console.warn(`[wb] no token: no .wb/server.json beside ${model}. Start \`wb serve -f ${model}\` ` +
          "or set WB_TOKEN; writes and live updates will be refused.");
      }
      return html.replaceAll(TOKEN_PLACEHOLDER, escapeHtml(token));
    },
  };
}
