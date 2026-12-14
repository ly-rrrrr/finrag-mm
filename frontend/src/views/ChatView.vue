<script setup lang="ts">
import { ElMessage, ElMessageBox } from 'element-plus'
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'

import { ask, chatApi, documentApi, kbApi } from '@/api'
import type { ChatMessage, Citation, Conversation, KnowledgeBase } from '@/api/types'
import { renderAnswer } from '@/utils/markdown'

const props = defineProps<{ id: number }>()

const kb = ref<KnowledgeBase>()
const conversations = ref<Conversation[]>([])
const activeId = ref<number>()
const messages = ref<ChatMessage[]>([])
const input = ref('')
const streaming = ref(false)
const progress = ref('')
const listEl = ref<HTMLElement>()
let controller: AbortController | undefined

const drawer = ref(false)
const activeCitation = ref<Citation>()

const STAT_LABELS: [string, string][] = [
  ['retrieve_ms', '检索'],
  ['rerank_ms', '重排'],
  ['first_token_ms', '首字'],
  ['total_ms', '总耗时'],
]

const canSend = computed(() => !!input.value.trim() && !streaming.value)

async function loadConversations() {
  conversations.value = await chatApi.list(props.id)
}

async function openConversation(id: number) {
  if (streaming.value) return
  activeId.value = id
  messages.value = await chatApi.messages(id)
  scrollToBottom()
}

async function newConversation() {
  if (streaming.value) return
  const conv = await chatApi.create(props.id)
  conversations.value.unshift(conv)
  activeId.value = conv.id
  messages.value = []
}

async function removeConversation(conv: Conversation) {
  await ElMessageBox.confirm(`删除对话「${conv.title}」？`, '删除对话', { type: 'warning' })
  await chatApi.remove(conv.id)
  conversations.value = conversations.value.filter((c) => c.id !== conv.id)
  if (activeId.value === conv.id) {
    activeId.value = undefined
    messages.value = []
  }
}

function scrollToBottom() {
  nextTick(() => listEl.value?.scrollTo({ top: listEl.value.scrollHeight }))
}

async function send() {
  const question = input.value.trim()
  if (!question || streaming.value) return
  if (!activeId.value) await newConversation()
  const convId = activeId.value!
  input.value = ''
  const now = new Date().toISOString()
  messages.value.push({ id: -Date.now(), role: 'user', content: question, citations: [], stats: {}, created_at: now })
  messages.value.push({ id: 0, role: 'assistant', content: '', citations: [], stats: {}, created_at: now })
  // 通过数组取回响应式代理，流式更新时界面才会刷新
  const reply = messages.value[messages.value.length - 1]!
  streaming.value = true
  progress.value = ''
  controller = new AbortController()
  scrollToBottom()
  try {
    await ask(
      convId,
      question,
      {
        onProgress: (_step, message) => (progress.value = message),
        onCitations: (citations) => {
          reply.citations = citations
          progress.value = '正在生成回答…'
        },
        onDelta: (text) => {
          reply.content += text
          scrollToBottom()
        },
        onError: (message) => ElMessage.error(`回答失败：${message}`),
        onDone: (messageId, stats) => {
          reply.id = messageId
          reply.stats = stats
        },
      },
      controller.signal,
    )
  } catch (err) {
    if ((err as Error).name !== 'AbortError') ElMessage.error((err as Error).message)
  } finally {
    streaming.value = false
    controller = undefined
    loadConversations()
  }
}

function stop() {
  controller?.abort()
}

function onAnswerClick(msg: ChatMessage, event: MouseEvent) {
  const target = (event.target as HTMLElement).closest('[data-cite]') as HTMLElement | null
  if (!target) return
  const citation = msg.citations.find((c) => c.index === Number(target.dataset.cite))
  if (citation) showCitation(citation)
}

function showCitation(c: Citation) {
  activeCitation.value = c
  drawer.value = true
}

function pageText(c: Citation) {
  if (!c.page_start) return ''
  return c.page_start === c.page_end ? `第 ${c.page_start} 页` : `第 ${c.page_start}-${c.page_end} 页`
}

/** 父块原文中高亮命中的子块，方便核对。 */
const highlightedContext = computed(() => {
  const c = activeCitation.value
  if (!c) return ''
  const escape = (s: string) => s.replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[ch]!)
  const ctx = escape(c.context)
  const hit = escape(c.content)
  const pos = ctx.indexOf(hit)
  return pos >= 0 ? `${ctx.slice(0, pos)}<mark>${hit}</mark>${ctx.slice(pos + hit.length)}` : ctx
})

function onKeydown(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault()
    send()
  }
}

onMounted(async () => {
  ;[kb.value] = await Promise.all([kbApi.get(props.id), loadConversations()])
  if (conversations.value[0]) await openConversation(conversations.value[0].id)
})
onBeforeUnmount(stop)
</script>

<template>
  <div class="chat-page">
    <aside class="sidebar">
      <el-button type="primary" plain class="new-btn" @click="newConversation">新对话</el-button>
      <div
        v-for="c in conversations"
        :key="c.id"
        class="conv"
        :class="{ active: c.id === activeId }"
        @click="openConversation(c.id)"
      >
        <span class="conv-title">{{ c.title }}</span>
        <el-button link size="small" class="conv-del" @click.stop="removeConversation(c)">删除</el-button>
      </div>
    </aside>

    <section class="main">
      <el-page-header @back="$router.push(`/kbs/${id}`)">
        <template #content>{{ kb?.name ?? '知识库' }} · 问答</template>
      </el-page-header>

      <div ref="listEl" class="messages">
        <el-empty v-if="!messages.length" description="针对知识库里的文档提问，回答会标注引用来源" />
        <div v-for="(m, i) in messages" :key="m.id || i" class="msg" :class="m.role">
          <div v-if="m.role === 'user'" class="bubble">{{ m.content }}</div>
          <div v-else class="bubble">
            <div v-if="!m.content && streaming && i === messages.length - 1" class="thinking">
              {{ progress || '正在检索并生成…' }}
            </div>
            <div class="answer" @click="onAnswerClick(m, $event)" v-html="renderAnswer(m.content, m.citations.length)" />
            <div v-if="m.citations.length" class="citations">
              <span class="label">引用</span>
              <el-tag
                v-for="c in m.citations"
                :key="c.index"
                size="small"
                effect="plain"
                class="cite-tag"
                @click="showCitation(c)"
              >
                [{{ c.index }}] {{ c.filename }} {{ pageText(c) }}
              </el-tag>
            </div>
            <div v-if="m.stats.total_ms" class="stats">
              <template v-for="[key, label] in STAT_LABELS" :key="key">
                <span v-if="m.stats[key] !== undefined">{{ label }} {{ m.stats[key] }} ms</span>
              </template>
              <span v-if="m.stats.rewritten_query">· 检索用问题：{{ m.stats.rewritten_query }}</span>
              <span v-if="(m.stats.rounds?.length ?? 0) > 1">
                · 相关度偏低已补检：{{ m.stats.rounds![1]!.queries.slice(1).join('；') }}
              </span>
            </div>
          </div>
        </div>
      </div>

      <div class="composer">
        <el-input
          v-model="input"
          type="textarea"
          :autosize="{ minRows: 2, maxRows: 6 }"
          placeholder="输入问题，Enter 发送，Shift+Enter 换行"
          @keydown="onKeydown"
        />
        <el-button v-if="streaming" type="warning" @click="stop">停止</el-button>
        <el-button v-else type="primary" :disabled="!canSend" @click="send">发送</el-button>
      </div>
    </section>

    <el-drawer v-model="drawer" :title="activeCitation ? `引用 [${activeCitation.index}]` : ''" size="40%">
      <template v-if="activeCitation">
        <p class="meta">
          <strong>{{ activeCitation.filename }}</strong>
          {{ pageText(activeCitation) }}
          <el-tag v-if="activeCitation.source_type !== 'text'" size="small">
            {{ activeCitation.source_type === 'table' ? '表格' : '图片描述' }}
          </el-tag>
        </p>
        <p v-if="activeCitation.heading" class="meta">章节：{{ activeCitation.heading }}</p>
        <p class="meta">相关度：{{ activeCitation.score }}</p>
        <el-button
          size="small"
          @click="documentApi.openFile(activeCitation.document_id, activeCitation.page_start)"
        >
          查看原文{{ activeCitation.page_start ? `（第 ${activeCitation.page_start} 页）` : '' }}
        </el-button>
        <pre class="context" v-html="highlightedContext" />
      </template>
    </el-drawer>
  </div>
</template>

<style scoped>
.chat-page {
  display: flex;
  height: calc(100vh - 100px);
  gap: 16px;
}
.sidebar {
  width: 220px;
  flex-shrink: 0;
  overflow-y: auto;
  background: var(--el-bg-color);
  border-radius: 6px;
  padding: 12px;
}
.new-btn {
  width: 100%;
  margin-bottom: 8px;
}
.conv {
  display: flex;
  align-items: center;
  padding: 8px;
  border-radius: 4px;
  cursor: pointer;
}
.conv:hover,
.conv.active {
  background: var(--el-fill-color-light);
}
.conv-title {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.conv-del {
  visibility: hidden;
}
.conv:hover .conv-del {
  visibility: visible;
}
.main {
  flex: 1;
  display: flex;
  flex-direction: column;
  min-width: 0;
}
.messages {
  flex: 1;
  overflow-y: auto;
  padding: 16px 0;
}
.msg {
  display: flex;
  margin-bottom: 16px;
}
.msg.user {
  justify-content: flex-end;
}
.bubble {
  max-width: 80%;
  padding: 10px 14px;
  border-radius: 8px;
  background: var(--el-bg-color);
  line-height: 1.7;
}
.msg.user .bubble {
  background: var(--el-color-primary-light-8);
  white-space: pre-wrap;
}
.thinking {
  color: var(--el-text-color-secondary);
}
.answer :deep(p) {
  margin: 0.3em 0;
}
.answer :deep(table) {
  border-collapse: collapse;
  margin: 6px 0;
}
.answer :deep(th),
.answer :deep(td) {
  border: 1px solid var(--el-border-color);
  padding: 4px 8px;
}
.answer :deep(.cite) {
  color: var(--el-color-primary);
  cursor: pointer;
  margin: 0 1px;
}
.citations {
  margin-top: 8px;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.label,
.stats {
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.stats {
  margin-top: 6px;
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
}
.cite-tag {
  cursor: pointer;
}
.composer {
  display: flex;
  gap: 8px;
  align-items: flex-end;
}
.meta {
  margin: 4px 0;
}
.context {
  white-space: pre-wrap;
  font-family: inherit;
  line-height: 1.7;
  background: var(--el-fill-color-lighter);
  padding: 12px;
  border-radius: 6px;
}
.context :deep(mark) {
  background: var(--el-color-warning-light-7);
}
</style>
