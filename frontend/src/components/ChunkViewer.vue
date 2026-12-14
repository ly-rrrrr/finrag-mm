<script setup lang="ts">
import { ref, watch } from 'vue'

import { documentApi } from '@/api'
import type { ChunkItem, KbDocument } from '@/api/types'
import { renderMarkdown } from '@/utils/markdown'

const props = defineProps<{ doc: KbDocument | null }>()
const visible = defineModel<boolean>({ required: true })

const TYPE_LABEL: Record<string, string> = { text: '正文', table: '表格', image: '图片描述' }
const TYPE_TAG: Record<string, 'info' | 'success' | 'warning'> = { text: 'info', table: 'success', image: 'warning' }

const items = ref<ChunkItem[]>([])
const counts = ref<Record<string, number>>({})
const total = ref(0)
const page = ref(1)
const size = 20
const sourceType = ref('')
const keyword = ref('')
const loading = ref(false)
// 展开查看的父块（回答时实际交给大模型的上下文）
const parents = ref<Record<number, ChunkItem | 'loading'>>({})
// 图片块的原图（入库时保存，回答时会再次交给 VLM 读图）
const images = ref<Record<number, string | 'loading' | 'error'>>({})

async function toggleImage(c: ChunkItem) {
  const cur = images.value[c.id]
  if (cur) {
    if (cur.startsWith('blob:')) URL.revokeObjectURL(cur)
    delete images.value[c.id]
    return
  }
  images.value[c.id] = 'loading'
  try {
    images.value[c.id] = await documentApi.chunkImageUrl(c.id)
  } catch {
    images.value[c.id] = 'error'
  }
}

async function load() {
  if (!props.doc) return
  loading.value = true
  try {
    const data = await documentApi.chunks(props.doc.id, {
      source_type: sourceType.value || undefined,
      q: keyword.value.trim() || undefined,
      page: page.value,
      size,
    })
    items.value = data.items
    total.value = data.total
    counts.value = data.counts
  } finally {
    loading.value = false
  }
}

function search() {
  page.value = 1
  load()
}

async function toggleParent(c: ChunkItem) {
  if (!c.parent_id) return
  if (parents.value[c.parent_id]) {
    delete parents.value[c.parent_id]
    return
  }
  parents.value[c.parent_id] = 'loading'
  parents.value[c.parent_id] = await documentApi.chunk(c.parent_id)
}

function pageText(c: ChunkItem) {
  if (!c.page_start) return ''
  return c.page_end && c.page_end !== c.page_start ? `第 ${c.page_start}-${c.page_end} 页` : `第 ${c.page_start} 页`
}

watch(
  () => [visible.value, props.doc?.id],
  ([open]) => {
    if (!open) return
    page.value = 1
    sourceType.value = ''
    keyword.value = ''
    parents.value = {}
    images.value = {}
    load()
  },
)
</script>

<template>
  <el-drawer v-model="visible" :title="doc ? `切片：${doc.filename}` : '切片'" size="55%">
    <div class="toolbar">
      <el-radio-group v-model="sourceType" size="small" @change="search">
        <el-radio-button value="">全部 {{ Object.values(counts).reduce((a, b) => a + b, 0) }}</el-radio-button>
        <el-radio-button v-for="(label, key) in TYPE_LABEL" :key="key" :value="key">
          {{ label }} {{ counts[key] ?? 0 }}
        </el-radio-button>
      </el-radio-group>
      <el-input v-model="keyword" size="small" placeholder="搜索切片内容或章节" clearable class="search"
        @keyup.enter="search" @clear="search" />
    </div>

    <div v-loading="loading" class="list">
      <el-empty v-if="!loading && !items.length" description="没有切片" />
      <div v-for="(c, i) in items" :key="c.id" class="chunk">
        <div class="meta">
          <span class="no">#{{ (page - 1) * size + i + 1 }}</span>
          <el-tag size="small" :type="TYPE_TAG[c.source_type]">{{ TYPE_LABEL[c.source_type] }}</el-tag>
          <span>{{ pageText(c) }}</span>
          <span class="heading" :title="c.heading ?? ''">{{ c.heading }}</span>
          <span class="chars">{{ c.content.length }} 字</span>
          <el-button v-if="doc && c.page_start" link type="primary" size="small"
            @click="documentApi.openFile(doc.id, c.page_start)">原文</el-button>
          <el-button v-if="c.image_sha256" link type="primary" size="small" @click="toggleImage(c)">
            {{ images[c.id] ? '收起图片' : '图片' }}
          </el-button>
          <el-button v-if="c.parent_id" link type="primary" size="small" @click="toggleParent(c)">
            {{ parents[c.parent_id] ? '收起上下文' : '上下文' }}
          </el-button>
        </div>
        <div v-if="c.context" class="ctx" title="入库时由大模型生成，只用于检索，不会改动原文">检索上下文：{{ c.context }}</div>
        <!-- eslint-disable-next-line vue/no-v-html -->
        <div class="content" v-html="renderMarkdown(c.content)" />
        <div v-if="images[c.id]" class="image">
          <span v-if="images[c.id] === 'loading'">加载中…</span>
          <span v-else-if="images[c.id] === 'error'">原图不存在（旧版本入库未保存图片）</span>
          <img v-else :src="images[c.id]" alt="原图" />
        </div>
        <div v-if="c.parent_id && parents[c.parent_id]" class="parent">
          <div class="parent-title">所属父块（命中后回填给大模型的上下文）</div>
          <span v-if="parents[c.parent_id] === 'loading'">加载中…</span>
          <!-- eslint-disable-next-line vue/no-v-html -->
          <div v-else class="content" v-html="renderMarkdown((parents[c.parent_id] as ChunkItem).content)" />
        </div>
      </div>
    </div>

    <el-pagination v-if="total > size" v-model:current-page="page" :page-size="size" :total="total"
      layout="prev, pager, next, total" small class="pager" @current-change="load" />
  </el-drawer>
</template>

<style scoped>
.toolbar {
  display: flex;
  gap: 12px;
  align-items: center;
  margin-bottom: 12px;
  flex-wrap: wrap;
}
.search {
  width: 220px;
}
.chunk {
  border: 1px solid var(--el-border-color-lighter);
  border-radius: 6px;
  padding: 8px 12px;
  margin-bottom: 10px;
}
.meta {
  display: flex;
  gap: 8px;
  align-items: center;
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.meta .no {
  font-weight: 600;
}
.meta .heading {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.content {
  font-size: 13px;
  line-height: 1.6;
  margin-top: 6px;
  overflow-x: auto;
}
.content :deep(table) {
  border-collapse: collapse;
}
.content :deep(th),
.content :deep(td) {
  border: 1px solid var(--el-border-color);
  padding: 2px 6px;
}
.content :deep(p) {
  margin: 0.2em 0;
}
.ctx {
  font-size: 12px;
  color: var(--el-text-color-secondary);
  background: var(--el-fill-color-light);
  padding: 4px 8px;
  border-radius: 4px;
  margin-bottom: 6px;
}
.image img {
  max-width: 100%;
  border: 1px solid var(--el-border-color-lighter);
  margin-top: 6px;
}
.parent {
  margin-top: 8px;
  padding: 8px;
  background: var(--el-fill-color-light);
  border-radius: 4px;
}
.parent-title {
  font-size: 12px;
  color: var(--el-text-color-secondary);
}
.pager {
  margin-top: 8px;
  justify-content: center;
}
</style>
