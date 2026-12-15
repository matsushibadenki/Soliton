import { defineConfig } from "vite";
export default defineConfig({
  build: {
    target: ["chrome107", "edge107", "firefox104", "safari16"],
    license: { fileName: "frontend-licenses.md" },
  },
  server: {
    watch: { ignored: ["**/target/**", "**/Strata-apple/**", "**/vLLM-apple/**"] },
    proxy: {
      "/studio": "http://127.0.0.1:8080",
      "/v1": "http://127.0.0.1:8080",
      "/status": "http://127.0.0.1:8080",
    },
  },
});
