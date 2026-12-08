import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { normalizeBasePath } from './src/base-path.mjs';

export default defineConfig(() => {
  const target = process.env.BACKEND_URL || 'http://127.0.0.1:3210';
  const base = normalizeBasePath(process.env.VITE_BASE_PATH || process.env.APP_BASE_PATH || '/');
  return {
  base,
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: { '/api': target, '/assets/images': target },
  },
  build: {
    outDir: 'dist', sourcemap: false,
    // The document CSP permits same-origin fonts. Keep small KaTeX fonts as
    // static files too, rather than letting Vite turn them into data URLs.
    assetsInlineLimit: filePath => /\.(?:woff2?|ttf|otf)$/i.test(filePath) ? false : undefined,
  },
  };
});
