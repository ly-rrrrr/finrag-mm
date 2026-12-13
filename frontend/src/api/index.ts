import { http } from './http'
import type { IngestJob, KbDocument, KnowledgeBase, User } from './types'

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
  update: (id: number, body: { name?: string; description?: string }) =>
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
  reingest: (id: number) => http.post<KbDocument>(`/documents/${id}/reingest`).then((r) => r.data),
  remove: (id: number) => http.delete(`/documents/${id}`),
}

export const jobApi = {
  cancel: (id: number) => http.post<IngestJob>(`/jobs/${id}/cancel`).then((r) => r.data),
}
