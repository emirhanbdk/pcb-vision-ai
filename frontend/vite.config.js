import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // server.py CORS listesindeki port ile ayni
    port: 5173,
    strictPort: true,
    // /predict istekleri yerel FastAPI sunucusuna yonlendirilir
    proxy: {
      '/predict': 'http://127.0.0.1:8000'
    }
  }
})
