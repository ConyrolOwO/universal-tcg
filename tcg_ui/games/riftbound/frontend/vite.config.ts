import { defineConfig, type ProxyOptions } from 'vite';
import react from '@vitejs/plugin-react';

const backend = 'http://127.0.0.1:8782';
function proxyFor(port: number): ProxyOptions {
  return {
    target: backend,
    changeOrigin: true,
    configure(proxy) {
      proxy.on('proxyReq', (outgoing, incoming) => {
        if (incoming.headers.origin === 'http://127.0.0.1:' + port) {
          outgoing.setHeader('Origin', backend);
        }
      });
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [react()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
  server: {
    host: '127.0.0.1',
    port: 5174,
    strictPort: true,
    fs: { allow: ['.', '../../../common'] },
    proxy: { '/api': proxyFor(5174) },
  },
  preview: {
    host: '127.0.0.1',
    port: 4174,
    strictPort: true,
    proxy: { '/api': proxyFor(4174) },
  },
});
