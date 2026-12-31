import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';

const outDir = process.env.MLXCEL_WEBUI_OUT_DIR ?? resolve(fileURLToPath(new URL('.', import.meta.url)), '../src/webui/assets');

// The response validator (src/api/jsonSchema.ts) reads only `components.schemas` of the API contract, so the bundle
// carries that part alone, without the descriptions: about 5 KB gzip less in the first bundle. The development
// server and the unit tests read the whole file.
export const contractSchemas: Plugin = {
  name: 'mlxcel-contract-schemas',
  apply: 'build',
  enforce: 'pre',
  load(id) {
    if (!id.endsWith('/docs/webui/api.yaml?raw')) return null;
    // A property named `description` is a schema (an object); the annotation is a string.
    const withoutProse = (key: string, value: unknown): unknown => (key === 'description' && typeof value === 'string' ? undefined : value);
    const { components } = JSON.parse(readFileSync(id.slice(0, -'?raw'.length), 'utf8'), withoutProse) as { components: { schemas: unknown } };
    return `export default ${JSON.stringify(JSON.stringify({ components: { schemas: components.schemas } }))};`;
  },
};

export default defineConfig({
  base: './',
  plugins: [contractSchemas, react()],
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
