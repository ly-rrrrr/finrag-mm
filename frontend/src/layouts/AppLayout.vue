<script setup lang="ts">
import { useRouter } from 'vue-router'

import { useAuthStore } from '@/stores/auth'

const auth = useAuthStore()
const router = useRouter()

function logout() {
  auth.logout()
  router.replace('/login')
}
</script>

<template>
  <el-container class="layout">
    <el-header class="header">
      <router-link to="/kbs" class="brand">FinRAG-MM</router-link>
      <el-menu mode="horizontal" :router="true" :default-active="$route.path" :ellipsis="false" class="menu">
        <el-menu-item index="/kbs">知识库</el-menu-item>
      </el-menu>
      <div class="user">
        <span>{{ auth.user?.username }}</span>
        <el-button link type="primary" @click="logout">退出</el-button>
      </div>
    </el-header>
    <el-main>
      <router-view />
    </el-main>
  </el-container>
</template>

<style scoped>
.layout {
  height: 100%;
}
.header {
  display: flex;
  align-items: center;
  gap: 24px;
  background: var(--el-bg-color);
  border-bottom: 1px solid var(--el-border-color-light);
}
.brand {
  font-weight: 600;
  font-size: 18px;
  color: var(--el-text-color-primary);
  text-decoration: none;
}
.menu {
  flex: 1;
  border-bottom: none;
}
.user {
  display: flex;
  align-items: center;
  gap: 12px;
}
</style>
