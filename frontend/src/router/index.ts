import { createRouter, createWebHistory } from 'vue-router'

import { useAuthStore } from '@/stores/auth'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/login', name: 'login', component: () => import('@/views/LoginView.vue'), meta: { public: true } },
    {
      path: '/',
      component: () => import('@/layouts/AppLayout.vue'),
      children: [
        { path: '', redirect: '/kbs' },
        { path: 'kbs', name: 'kbs', component: () => import('@/views/KnowledgeBaseList.vue') },
        {
          path: 'kbs/:id',
          name: 'kb-detail',
          component: () => import('@/views/KnowledgeBaseDetail.vue'),
          props: (route) => ({ id: Number(route.params.id) }),
        },
        {
          path: 'kbs/:id/chat',
          name: 'kb-chat',
          component: () => import('@/views/ChatView.vue'),
          props: (route) => ({ id: Number(route.params.id) }),
        },
      ],
    },
    { path: '/:pathMatch(.*)*', redirect: '/kbs' },
  ],
})

router.beforeEach(async (to) => {
  const auth = useAuthStore()
  if (to.meta.public) return true
  if (!auth.token) return { name: 'login', query: { redirect: to.fullPath } }
  await auth.fetchMe()
  return true
})

export default router
