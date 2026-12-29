import { defineConfig } from 'vite';
import preact from '@preact/preset-vite';

export default defineConfig({
  plugins: [preact()],
  server: { port: 5173, proxy: { '/graphql': 'http://127.0.0.1:8000', '/report': 'http://127.0.0.1:8000' } },
  build: { outDir: 'dist' },
});
