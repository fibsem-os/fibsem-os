import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// The MCP Apps view (fibsem/ai/agent/mcp/views.py): one HTML file with its
// script and styles inlined, since a host serves it as a single resource.
export default defineConfig({
  plugins: [react(), tailwindcss(), viteSingleFile()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  build: {
    outDir: "../fibsem/ai/agent/mcp/views",
    emptyOutDir: true,
    rollupOptions: { input: fileURLToPath(new URL("./view.html", import.meta.url)) },
  },
});
