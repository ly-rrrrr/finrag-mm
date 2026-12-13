import axios, { AxiosError } from 'axios'
import { ElMessage } from 'element-plus'

export const TOKEN_KEY = 'finrag_token'

export const http = axios.create({ baseURL: '/api', timeout: 60_000 })

http.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_KEY)
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

http.interceptors.response.use(
  (resp) => resp,
  (error: AxiosError<{ detail?: unknown }>) => {
    const status = error.response?.status
    if (status === 401 && !error.config?.url?.endsWith('/auth/login')) {
      localStorage.removeItem(TOKEN_KEY)
      const redirect = encodeURIComponent(location.pathname)
      location.href = `/login?redirect=${redirect}`
      return Promise.reject(error)
    }
    const detail = error.response?.data?.detail
    ElMessage.error(typeof detail === 'string' ? detail : error.message)
    return Promise.reject(error)
  },
)
