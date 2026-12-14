import { fileURLToPath, URL } from 'node:url'

import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [vue()],
  resolve: {
    alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
  },
  server: {
    // 开发时把 /api 转发到本机后端，和生产环境 Nginx 同源反代保持一致
    proxy: { '/api': { target: process.env.VITE_API_TARGET ?? 'http://localhost:8001', changeOrigin: true } },
  },
})
