<script setup lang="ts">
import { ElMessage, ElMessageBox, type UploadRequestOptions } from 'element-plus'
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'

import { documentApi, jobApi, kbApi } from '@/api'
import type { JobStatus, KbDocument, KnowledgeBase } from '@/api/types'
import ChunkViewer from '@/components/ChunkViewer.vue'

const props = defineProps<{ id: number }>()

const kb = ref<KnowledgeBase>()
const docs = ref<KbDocument[]>([])
const loading = ref(false)
const uploadPercent = ref<number | null>(null)
const chunkDoc = ref<KbDocument | null>(null)
const chunkVisible = ref(false)
// 检索设置：精排后交给生成模型的条数（不填 = 用服务端 RERANK_TOP_N，默认 8）
const topN = ref<number | undefined>()
const savingTopN = ref(false)
async function saveTopN() {
  savingTopN.value = true
  try {
    kb.value = await kbApi.update(props.id, { config: { top_n: topN.value ?? null } })
    ElMessage.success(topN.value ? `问答时取前 ${topN.value} 条资料` : '已恢复默认条数')
  } finally {
    savingTopN.value = false
  }
}

function showChunks(doc: KbDocument) {
  chunkDoc.value = doc
  chunkVisible.value = true
}

const ACCEPT = '.pdf,.docx,.pptx,.xlsx,.md,.txt,.png,.jpg,.jpeg'
const STAGE_LABEL: Record<string, string> = {
  validate: '校验',
  parse: '解析',
  caption: '图片描述',
  chunk: '切块',
  context: '上下文增强',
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

// 后端用 JSONB 存统计，键顺序不保证，这里按入库流程排序展示
const STAT_LABEL: [string, string][] = [
  ['pages', '页数'],
  ['pages_fast', '快速解析页'],
  ['parser', '解析器'],
  ['mineru_sec', 'MinerU 耗时（秒）'],
  ['context_calls', '上下文增强调用 LLM'],
  ['context_cached', '上下文复用缓存'],
  ['context_failed', '上下文生成失败'],
  ['mineru_cached', 'MinerU 结果复用缓存'],
  ['text_layer_garbled', '文字层乱码比例（已强制 OCR）'],
  ['mineru_error', 'MinerU 失败（已退回快速解析）'],
  ['pages_docling', 'Docling 解析页'],
  ['route_reasons', '走 Docling 的原因'],
  ['docling_errors', 'Docling 失败页（已退回）'],
  ['docling_unavailable', 'Docling 不可用'],
  ['docling_sec', 'Docling 耗时（秒）'],
  ['blocks', '内容块'],
  ['tables', '表格'],
  ['tables_continued', '跨页续表（已拼接）'],
  ['tables_broken', '结构识别坏的表（改用 VLM 看截图）'],
  ['mineru_images', 'MinerU 裁出的图表'],
  ['images_found', '图片出现次数'],
  ['images_repeated', '重复出现（跳过）'],
  ['vector_charts', '矢量图表（渲染成图）'],
  ['images_total', '抽取的图片'],
  ['images_filtered', '过滤的小图'],
  ['images_unique', '去重后待描述'],
  ['images_cached', '复用历史描述'],
  ['vlm_calls', 'VLM 调用'],
  ['vlm_failed', 'VLM 失败'],
  ['vlm_skipped', 'VLM 跳过原因'],
  ['images_described', '有效图片描述'],
  ['parent_chunks', '父块'],
  ['child_chunks', '子块'],
  ['chunks_unchanged', '与上一版相比未变的子块'],
  ['chunks_added', '新增 / 改动的子块'],
  ['chunks_removed', '删除的子块'],
  ['chunks_reused', '复用旧向量'],
  ['chunks_embedded', '重新向量化'],
  ['embedding_calls', 'Embedding 调用'],
  ['version', '版本'],
]

const REASON_LABEL: Record<string, string> = {
  table: '表格',
  complex_table: '复杂表格',
  numeric_table: '数字报表',
  scanned: '扫描页',
  multi_column: '多栏',
  forced: '强制',
}

function formatStat(value: unknown) {
  if (value && typeof value === 'object') {
    return Object.entries(value as Record<string, unknown>)
      .map(([k, v]) => `${REASON_LABEL[k] ?? k} ${v}`)
      .join('、')
  }
  return String(value)
}

function statRows(stats: Record<string, unknown>) {
  const rows = STAT_LABEL.filter(([key]) => key in stats).map(([key, label]) => ({ label, value: formatStat(stats[key]) }))
  for (const stage of Object.keys(STAGE_LABEL)) {
    const value = stats[`${stage}_sec`]
    if (value !== undefined) rows.push({ label: `${STAGE_LABEL[stage]}耗时`, value: `${value} s` })
  }
  return rows
}

// 入库耗时：进行中的任务每秒刷新（相对开始时间），结束的任务显示总耗时
const now = ref(Date.now())
const clock = window.setInterval(() => (now.value = Date.now()), 1000)
onBeforeUnmount(() => window.clearInterval(clock))

function formatDuration(ms: number) {
  const sec = Math.max(0, Math.round(ms / 1000))
  const h = Math.floor(sec / 3600)
  const m = Math.floor((sec % 3600) / 60)
  const s = sec % 60
  const mmss = `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
  return h ? `${h}:${mmss}` : mmss
}

function elapsedText(doc: KbDocument) {
  const job = doc.latest_job
  if (!job?.started_at) return job?.status === 'queued' ? '等待中' : ''
  const start = new Date(job.started_at).getTime()
  const end = job.finished_at ? new Date(job.finished_at).getTime() : now.value
  return formatDuration(end - start)
}

function timeTitle(doc: KbDocument) {
  const job = doc.latest_job
  if (!job?.started_at) return ''
  const fmt = (t: string) => new Date(t).toLocaleString()
  return `开始：${fmt(job.started_at)}` + (job.finished_at ? `\n结束：${fmt(job.finished_at)}` : '')
}

const isActive = (d: KbDocument) => d.latest_job?.status === 'queued' || d.latest_job?.status === 'running'
const hasActive = computed(() => docs.value.some(isActive))

async function load(silent = false) {
  if (!silent) loading.value = true
  try {
    ;[kb.value, docs.value] = await Promise.all([kbApi.get(props.id), documentApi.list(props.id)])
    const configured = kb.value?.config?.top_n
    topN.value = typeof configured === 'number' ? configured : undefined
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
    const doc = await documentApi.upload(props.id, options.file, (p) => (uploadPercent.value = p))
    ElMessage.success(
      doc.version > 0
        ? `「${doc.filename}」已存在，作为新版本入库（构建完成前继续使用第 ${doc.version} 版）`
        : `已上传 ${options.file.name}，开始入库`,
    )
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

// 上传新版本：选文件后直接提交，构建期间旧版本照常可检索
const versionInput = ref<HTMLInputElement>()
const versionDoc = ref<KbDocument | null>(null)
function pickVersion(doc: KbDocument) {
  versionDoc.value = doc
  if (versionInput.value) {
    versionInput.value.accept = `.${doc.file_type}`
    versionInput.value.value = ''
    versionInput.value.click()
  }
}
async function uploadVersion(event: Event) {
  const file = (event.target as HTMLInputElement).files?.[0]
  const doc = versionDoc.value
  if (!file || !doc) return
  try {
    await documentApi.uploadVersion(doc.id, file)
    ElMessage.success(`已上传「${doc.filename}」的新版本，构建完成前继续使用第 ${doc.version} 版`)
    await load(true)
    startPolling()
  } catch {
    // 内容没变 / 类型不符等错误由拦截器弹出
  }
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
    <template #extra>
      <el-popover placement="bottom-end" :width="280" trigger="click">
        <template #reference>
          <el-button>检索设置</el-button>
        </template>
        <div class="setting">
          <span>返回资料条数</span>
          <el-input-number v-model="topN" :min="1" :max="20" placeholder="默认 8" controls-position="right" />
        </div>
        <div class="hint">精排后交给模型的条数。条数少更省 token、干扰更少，条数多更不容易漏。留空用默认值。</div>
        <el-button type="primary" size="small" :loading="savingTopN" @click="saveTopN">保存</el-button>
      </el-popover>
      <el-button type="primary" @click="$router.push(`/kbs/${id}/chat`)">进入问答</el-button>
    </template>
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
      <div class="hint">
        支持 PDF、Word、PPT、Excel、Markdown、TXT、图片；相同内容的文件会被自动拦截，同名文件作为新版本增量更新
      </div>
    </div>
    <el-progress v-else :percentage="uploadPercent" />
  </el-upload>

  <el-table v-loading="loading" :data="docs" empty-text="还没有文档">
    <el-table-column label="文件名" min-width="220" show-overflow-tooltip>
      <template #default="{ row }">
        <el-link type="primary" :underline="false" title="查看原文" @click="documentApi.openFile(row.id)">
          {{ row.filename }}
        </el-link>
      </template>
    </el-table-column>
    <el-table-column label="大小" width="100">
      <template #default="{ row }">{{ formatSize(row.file_size) }}</template>
    </el-table-column>
    <el-table-column label="状态" width="100">
      <template #default="{ row }">
        <el-tag v-if="row.latest_job" :type="JOB_TAG[row.latest_job.status as JobStatus].type">
          {{ row.version && isActive(row) ? '更新中' : JOB_TAG[row.latest_job.status as JobStatus].text }}
        </el-tag>
        <div v-if="row.version" class="version" :title="isActive(row) ? '新版本构建完成前，检索继续使用这一版' : ''">
          第 {{ row.version }} 版
        </div>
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
    <el-table-column label="入库耗时" width="100">
      <template #default="{ row }">
        <span :title="timeTitle(row)">{{ elapsedText(row) }}</span>
      </template>
    </el-table-column>
    <el-table-column label="切块数" width="80">
      <template #default="{ row }">
        <el-link v-if="row.chunk_count" type="primary" :underline="false" title="查看切片" @click="showChunks(row)">
          {{ row.chunk_count }}
        </el-link>
        <span v-else>0</span>
      </template>
    </el-table-column>
    <el-table-column label="统计" width="80">
      <template #default="{ row }">
        <el-popover v-if="row.latest_job && Object.keys(row.latest_job.stats).length" placement="left" :width="280">
          <template #reference>
            <el-button link type="primary">查看</el-button>
          </template>
          <div v-for="r in statRows(row.latest_job.stats)" :key="r.label" class="stat-row">
            <span>{{ r.label }}</span><span>{{ r.value }}</span>
          </div>
        </el-popover>
      </template>
    </el-table-column>
    <el-table-column label="操作" width="260">
      <template #default="{ row }">
        <el-button v-if="isActive(row)" link type="warning" :disabled="row.latest_job.cancel_requested" @click="cancel(row)">
          取消
        </el-button>
        <template v-else>
          <el-button v-if="row.chunk_count" link type="primary" @click="showChunks(row)">切片</el-button>
          <el-button v-if="row.version" link type="primary" @click="pickVersion(row)">新版本</el-button>
          <el-button link type="primary" @click="reingest(row)">重新入库</el-button>
          <el-button link type="danger" @click="remove(row)">删除</el-button>
        </template>
      </template>
    </el-table-column>
  </el-table>
  <ChunkViewer v-model="chunkVisible" :doc="chunkDoc" />
  <input ref="versionInput" type="file" style="display: none" @change="uploadVersion" />
</template>

<style scoped>
.desc {
  color: var(--el-text-color-secondary);
}
.uploader {
  margin: 16px 0;
}
.setting {
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.setting + .hint {
  margin-bottom: 10px;
}
.hint {
  margin-top: 6px;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.version {
  margin-top: 2px;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.stat-row {
  display: flex;
  justify-content: space-between;
  font-size: 13px;
  line-height: 1.8;
}
.stage {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
</style>
