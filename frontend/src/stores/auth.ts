import { defineStore } from 'pinia'
import { ref } from 'vue'

import { authApi } from '@/api'
import { TOKEN_KEY } from '@/api/http'
import type { User } from '@/api/types'

export const useAuthStore = defineStore('auth', () => {
  const token = ref<string | null>(localStorage.getItem(TOKEN_KEY))
  const user = ref<User | null>(null)

  async function login(username: string, password: string) {
    token.value = await authApi.login(username, password)
    localStorage.setItem(TOKEN_KEY, token.value)
    user.value = await authApi.me()
  }

  async function fetchMe() {
    if (token.value && !user.value) user.value = await authApi.me()
  }

  function logout() {
    token.value = null
    user.value = null
    localStorage.removeItem(TOKEN_KEY)
  }

  return { token, user, login, fetchMe, logout }
})
