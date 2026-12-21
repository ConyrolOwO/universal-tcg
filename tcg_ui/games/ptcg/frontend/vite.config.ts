import { defineConfig } from "vite";

const backend = "http://127.0.0.1:8783";

export default defineConfig({
  server: {
    host: "127.0.0.1",
    port: 5175,
    strictPort: true,
    fs: { allow: [".", "../../../common"] },
    proxy: {
      "/api": {
        target: backend,
        changeOrigin: true,
        configure(proxy) {
          proxy.on("proxyReq", (request, incoming) => {
            if (incoming.headers.origin === "http://127.0.0.1:5175") {
              request.setHeader("Origin", backend);
            }
          });
        },
      },
    },
  },
});
