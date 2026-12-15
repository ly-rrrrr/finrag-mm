import { http, TOKEN_KEY } from './http'
import type {
  ChatMessage,
  ChunkItem,
  ChunkPage,
  Citation,
  Conversation,
  IngestJob,
  KbDocument,
  KnowledgeBase,
  User,
} from './types'

export const authApi = {
  async login(username: string, password: string): Promise<string> {
    const form = new URLSearchParams({ username, password })
    const { data } = await http.post<{ access_token: string }>('/auth/login', form)
    return data.access_token
  },
  me: () => http.get<User>('/auth/me').then((r) => r.data),
}

export const kbApi = {
  list: () => http.get<KnowledgeBase[]>('/knowledge-bases').then((r) => r.data),
  get: (id: number) => http.get<KnowledgeBase>(`/knowledge-bases/${id}`).then((r) => r.data),
  create: (body: { name: string; description?: string }) =>
    http.post<KnowledgeBase>('/knowledge-bases', body).then((r) => r.data),
  update: (
    id: number,
    body: { name?: string; description?: string; config?: Record<string, unknown> },
  ) =>
    http.patch<KnowledgeBase>(`/knowledge-bases/${id}`, body).then((r) => r.data),
  remove: (id: number) => http.delete(`/knowledge-bases/${id}`),
}

export const documentApi = {
  list: (kbId: number) => http.get<KbDocument[]>(`/knowledge-bases/${kbId}/documents`).then((r) => r.data),
  upload: (kbId: number, file: File, onProgress?: (percent: number) => void) => {
    const form = new FormData()
    form.append('file', file)
    return http
      .post<KbDocument>(`/knowledge-bases/${kbId}/documents`, form, {
        timeout: 0,
        onUploadProgress: (e) => e.total && onProgress?.(Math.round((e.loaded / e.total) * 100)),
      })
      .then((r) => r.data)
  },
  /** 上传已有文档的新版本：后台构建，完成后切换；只对改动的切片重新向量化 */
  uploadVersion: (id: number, file: File) => {
    const form = new FormData()
    form.append('file', file)
    return http.post<KbDocument>(`/documents/${id}/versions`, form, { timeout: 0 }).then((r) => r.data)
  },
  /** 在新标签页打开源文件；PDF 可带页码，浏览器自带的 PDF 阅读器会跳到该页 */
  async openFile(id: number, page?: number | null) {
    // 先同步打开空白页（点击事件里打开才不会被拦截弹窗），拿到文件后再跳转
    const win = window.open('', '_blank')
    try {
      const resp = await http.get<Blob>(`/documents/${id}/file`, { responseType: 'blob', timeout: 0 })
      const url = URL.createObjectURL(resp.data)
      const target = page ? `${url}#page=${page}` : url
      if (win) win.location.href = target
      else window.open(target, '_blank')
      window.setTimeout(() => URL.revokeObjectURL(url), 10 * 60 * 1000)
    } catch (err) {
      win?.close()
      throw err
    }
  },
  chunks: (id: number, params: { source_type?: string; q?: string; page?: number; size?: number }) =>
    http.get<ChunkPage>(`/documents/${id}/chunks`, { params }).then((r) => r.data),
  chunk: (chunkId: number) => http.get<ChunkItem>(`/chunks/${chunkId}`).then((r) => r.data),
  chunkImageUrl: (chunkId: number) =>
    http
      .get<Blob>(`/chunks/${chunkId}/image`, { responseType: 'blob' })
      .then((r) => URL.createObjectURL(r.data)),
  reingest: (id: number) => http.post<KbDocument>(`/documents/${id}/reingest`).then((r) => r.data),
  remove: (id: number) => http.delete(`/documents/${id}`),
}

export const jobApi = {
  cancel: (id: number) => http.post<IngestJob>(`/jobs/${id}/cancel`).then((r) => r.data),
}

export const chatApi = {
  list: (kbId: number) => http.get<Conversation[]>(`/knowledge-bases/${kbId}/conversations`).then((r) => r.data),
  create: (kbId: number) => http.post<Conversation>(`/knowledge-bases/${kbId}/conversations`, {}).then((r) => r.data),
  remove: (id: number) => http.delete(`/conversations/${id}`),
  messages: (id: number) => http.get<ChatMessage[]>(`/conversations/${id}/messages`).then((r) => r.data),
}

export interface AskHandlers {
  onProgress?: (step: string, message: string) => void
  onCitations?: (citations: Citation[], query: string) => void
  onDelta?: (text: string) => void
  onError?: (message: string) => void
  onDone?: (messageId: number, stats: ChatMessage['stats']) => void
}

/** 提问并读取 SSE 流。EventSource 不支持 POST 和自定义请求头，所以用 fetch 手动解析。 */
export async function ask(conversationId: number, content: string, handlers: AskHandlers, signal?: AbortSignal) {
  const resp = await fetch(`/api/conversations/${conversationId}/messages`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${localStorage.getItem(TOKEN_KEY) ?? ''}` },
    body: JSON.stringify({ content }),
    signal,
  })
  if (resp.status === 401) {
    localStorage.removeItem(TOKEN_KEY)
    location.href = `/login?redirect=${encodeURIComponent(location.pathname)}`
    return
  }
  if (!resp.ok || !resp.body) {
    const detail = await resp.json().catch(() => ({}))
    throw new Error(typeof detail.detail === 'string' ? detail.detail : `请求失败（${resp.status}）`)
  }
  const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    let sep: number
    while ((sep = buffer.indexOf('\n\n')) >= 0) {
      const raw = buffer.slice(0, sep)
      buffer = buffer.slice(sep + 2)
      let event = 'message'
      let data = ''
      for (const line of raw.split('\n')) {
        if (line.startsWith('event: ')) event = line.slice(7)
        else if (line.startsWith('data: ')) data += line.slice(6)
      }
      const payload = data ? JSON.parse(data) : {}
      if (event === 'progress') handlers.onProgress?.(payload.step, payload.message)
      else if (event === 'citations') handlers.onCitations?.(payload.citations, payload.query)
      else if (event === 'delta') handlers.onDelta?.(payload.text)
      else if (event === 'error') handlers.onError?.(payload.message)
      else if (event === 'done') handlers.onDone?.(payload.message_id, payload.stats)
    }
  }
}
