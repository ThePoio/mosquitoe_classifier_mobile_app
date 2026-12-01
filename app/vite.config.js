import { defineConfig } from 'vite'

export default defineConfig({
  base: './',
  // onnxruntime-web localiza su .wasm con new URL(..., import.meta.url).
  // Si Vite lo pre-empaqueta en node_modules/.vite/deps, esa ruta deja de existir
  // y el servidor devuelve index.html en lugar del binario WebAssembly.
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  server: {
    host: '0.0.0.0',
    allowedHosts: true,
  },
})