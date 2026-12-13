<script setup lang="ts">
import { ElMessageBox, type FormInstance } from 'element-plus'
import { onMounted, reactive, ref } from 'vue'

import { kbApi } from '@/api'
import type { KnowledgeBase } from '@/api/types'

const kbs = ref<KnowledgeBase[]>([])
const loading = ref(false)

const dialogVisible = ref(false)
const formRef = ref<FormInstance>()
const form = reactive({ name: '', description: '' })
const saving = ref(false)

async function load() {
  loading.value = true
  try {
    kbs.value = await kbApi.list()
  } finally {
    loading.value = false
  }
}

function openCreate() {
  form.name = ''
  form.description = ''
  dialogVisible.value = true
}

async function create() {
  if (!(await formRef.value?.validate().catch(() => false))) return
  saving.value = true
  try {
    await kbApi.create({ name: form.name, description: form.description || undefined })
    dialogVisible.value = false
    await load()
  } finally {
    saving.value = false
  }
}

async function remove(kb: KnowledgeBase) {
  await ElMessageBox.confirm(`删除知识库「${kb.name}」会同时删除其中 ${kb.document_count} 个文档和向量，确定吗？`, '删除知识库', {
    type: 'warning',
  })
  await kbApi.remove(kb.id)
  await load()
}

onMounted(load)
</script>

<template>
  <div class="toolbar">
    <h3>知识库</h3>
    <el-button type="primary" @click="openCreate">新建知识库</el-button>
  </div>

  <el-table v-loading="loading" :data="kbs" empty-text="还没有知识库，先新建一个">
    <el-table-column label="名称" min-width="180">
      <template #default="{ row }">
        <router-link :to="`/kbs/${row.id}`" class="kb-link">{{ row.name }}</router-link>
      </template>
    </el-table-column>
    <el-table-column prop="description" label="描述" min-width="240" show-overflow-tooltip />
    <el-table-column prop="document_count" label="文档数" width="100" />
    <el-table-column label="创建时间" width="180">
      <template #default="{ row }">{{ new Date(row.created_at).toLocaleString('zh-CN', { hour12: false }) }}</template>
    </el-table-column>
    <el-table-column label="操作" width="140">
      <template #default="{ row }">
        <el-button link type="primary" @click="$router.push(`/kbs/${row.id}/chat`)">问答</el-button>
        <el-button link type="danger" @click="remove(row)">删除</el-button>
      </template>
    </el-table-column>
  </el-table>

  <el-dialog v-model="dialogVisible" title="新建知识库" width="460px">
    <el-form ref="formRef" :model="form" label-position="top">
      <el-form-item label="名称" prop="name" :rules="[{ required: true, message: '请输入名称' }]">
        <el-input v-model="form.name" maxlength="128" />
      </el-form-item>
      <el-form-item label="描述">
        <el-input v-model="form.description" type="textarea" :rows="3" />
      </el-form-item>
    </el-form>
    <template #footer>
      <el-button @click="dialogVisible = false">取消</el-button>
      <el-button type="primary" :loading="saving" @click="create">创建</el-button>
    </template>
  </el-dialog>
</template>

<style scoped>
.kb-link {
  color: var(--el-color-primary);
  text-decoration: none;
}
.toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
</style>
