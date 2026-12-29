import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';

const outDir = process.env.MLXCEL_WEBUI_OUT_DIR ?? resolve(fileURLToPath(new URL('.', import.meta.url)), '../src/webui/assets');

export default defineConfig({
  base: './',
  plugins: [react()],
  server: {
    fs: { allow: ['..'] },
  },
  build: {
    outDir,
    emptyOutDir: true,
    sourcemap: false,
    assetsDir: 'assets',
    // The served CSP allows fonts from this origin only (font-src 'self'), so a small one is never inlined as a data: URI.
    assetsInlineLimit: (file) => (file.endsWith('.woff2') ? false : undefined),
    manifest: false,
    modulePreload: { polyfill: false },
    rollupOptions: {
      output: {
        entryFileNames: 'assets/[name]-[hash:8].js',
        chunkFileNames: 'assets/[name]-[hash:8].js',
        assetFileNames: 'assets/[name]-[hash:8][extname]',
      },
    },
  },
});
