import path from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
import { modelFile, serverUrl, wbDev } from "./wb-dev";

const here = path.dirname(fileURLToPath(import.meta.url));
const model = modelFile();
const target = serverUrl(model);

export default defineConfig({
  plugins: [react(), wbDev(model)],
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      "/api": { target, changeOrigin: true, ws: true },
      "/debug": { target, changeOrigin: true },
    },
  },
  build: {
    // The Python package serves this folder (src/wb/server.py); it is not committed.
    outDir: path.resolve(here, "../src/wb/web"),
    emptyOutDir: true,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules/three")) return "three";
          if (id.includes("node_modules/@codemirror") || id.includes("node_modules/@lezer")
            || id.includes("node_modules/@replit")) return "codemirror";
          return undefined;
        },
      },
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
