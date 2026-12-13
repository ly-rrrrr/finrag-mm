<script setup lang="ts">
import { ElMessage, ElMessageBox, type UploadRequestOptions } from 'element-plus'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

import { documentApi, jobApi, kbApi } from '@/api'
import type { JobStatus, KbDocument, KnowledgeBase } from '@/api/types'

const props = defineProps<{ id: number }>()

const kb = ref<KnowledgeBase>()
const docs = ref<KbDocument[]>([])
const loading = ref(false)
const uploadPercent = ref<number | null>(null)

const ACCEPT = '.pdf,.docx,.pptx,.xlsx,.md,.txt,.png,.jpg,.jpeg'
const STAGE_LABEL: Record<string, string> = {
  validate: '校验',
  parse: '解析',
  chunk: '切块',
  embed: '向量化',
  index: '写入索引',
}
const JOB_TAG: Record<JobStatus, { text: string; type: 'info' | 'primary' | 'success' | 'danger' | 'warning' }> = {
  queued: { text: '排队中', type: 'info' },
  running: { text: '入库中', type: 'primary' },
  succeeded: { text: '已完成', type: 'success' },
  failed: { text: '失败', type: 'danger' },
  cancelled: { text: '已取消', type: 'warning' },
}

const isActive = (d: KbDocument) => d.latest_job?.status === 'queued' || d.latest_job?.status === 'running'
const hasActive = computed(() => docs.value.some(isActive))

async function load(silent = false) {
  if (!silent) loading.value = true
  try {
    ;[kb.value, docs.value] = await Promise.all([kbApi.get(props.id), documentApi.list(props.id)])
  } finally {
    loading.value = false
  }
}

// 有进行中的任务时每 2 秒刷新一次进度（M3 之后可换成 SSE 推送）
let timer: number | undefined
function startPolling() {
  stopPolling()
  timer = window.setInterval(async () => {
    if (!hasActive.value) return stopPolling()
    await load(true)
  }, 2000)
}
function stopPolling() {
  if (timer) window.clearInterval(timer)
  timer = undefined
}

async function upload(options: UploadRequestOptions) {
  uploadPercent.value = 0
  try {
    await documentApi.upload(props.id, options.file, (p) => (uploadPercent.value = p))
    ElMessage.success(`已上传 ${options.file.name}，开始入库`)
    await load(true)
    startPolling()
  } catch {
    // 错误提示已由 http 拦截器统一弹出（如重复文件 409、超大 413）
  } finally {
    uploadPercent.value = null
  }
}

async function cancel(doc: KbDocument) {
  if (!doc.latest_job) return
  await jobApi.cancel(doc.latest_job.id)
  await load(true)
}

async function reingest(doc: KbDocument) {
  await documentApi.reingest(doc.id)
  await load(true)
  startPolling()
}

async function remove(doc: KbDocument) {
  await ElMessageBox.confirm(`删除「${doc.filename}」及其向量？`, '删除文档', { type: 'warning' })
  await documentApi.remove(doc.id)
  await load(true)
}

function formatSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`
}

function stageText(doc: KbDocument) {
  const job = doc.latest_job
  if (!job) return ''
  if (job.cancel_requested && job.status === 'running') return '正在取消…'
  return job.message ?? (job.stage ? STAGE_LABEL[job.stage] ?? job.stage : '')
}

onMounted(async () => {
  await load()
  if (hasActive.value) startPolling()
})
onBeforeUnmount(stopPolling)
</script>

<template>
  <el-page-header @back="$router.push('/kbs')">
    <template #content>{{ kb?.name ?? '知识库' }}</template>
  </el-page-header>
  <p v-if="kb?.description" class="desc">{{ kb.description }}</p>

  <el-upload
    drag
    multiple
    :accept="ACCEPT"
    :show-file-list="false"
    :http-request="upload"
    :disabled="uploadPercent !== null"
    class="uploader"
  >
    <div v-if="uploadPercent === null">
      拖拽文件到这里，或<em>点击上传</em>
      <div class="hint">支持 PDF、Word、PPT、Excel、Markdown、TXT、图片；同一知识库内相同内容的文件会被自动拦截</div>
    </div>
    <el-progress v-else :percentage="uploadPercent" />
  </el-upload>

  <el-table v-loading="loading" :data="docs" empty-text="还没有文档">
    <el-table-column prop="filename" label="文件名" min-width="220" show-overflow-tooltip />
    <el-table-column label="大小" width="100">
      <template #default="{ row }">{{ formatSize(row.file_size) }}</template>
    </el-table-column>
    <el-table-column label="状态" width="100">
      <template #default="{ row }">
        <el-tag v-if="row.latest_job" :type="JOB_TAG[row.latest_job.status as JobStatus].type">
          {{ JOB_TAG[row.latest_job.status as JobStatus].text }}
        </el-tag>
      </template>
    </el-table-column>
    <el-table-column label="进度" min-width="240">
      <template #default="{ row }">
        <template v-if="row.latest_job">
          <el-progress
            :percentage="Math.round(row.latest_job.progress * 100)"
            :status="row.latest_job.status === 'failed' ? 'exception' : row.latest_job.status === 'succeeded' ? 'success' : undefined"
          />
          <div class="stage" :title="row.latest_job.message ?? ''">{{ stageText(row) }}</div>
        </template>
      </template>
    </el-table-column>
    <el-table-column prop="chunk_count" label="切块数" width="90" />
    <el-table-column label="操作" width="170">
      <template #default="{ row }">
        <el-button v-if="isActive(row)" link type="warning" :disabled="row.latest_job.cancel_requested" @click="cancel(row)">
          取消
        </el-button>
        <template v-else>
          <el-button link type="primary" @click="reingest(row)">重新入库</el-button>
          <el-button link type="danger" @click="remove(row)">删除</el-button>
        </template>
      </template>
    </el-table-column>
  </el-table>
</template>

<style scoped>
.desc {
  color: var(--el-text-color-secondary);
}
.uploader {
  margin: 16px 0;
}
.hint {
  margin-top: 6px;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.stage {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
