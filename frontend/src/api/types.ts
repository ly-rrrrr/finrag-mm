export type DocumentStatus = 'pending' | 'processing' | 'completed' | 'failed' | 'cancelled'
export type JobStatus = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'

export interface User {
  id: number
  username: string
  is_admin: boolean
}

export interface KnowledgeBase {
  id: number
  name: string
  description: string | null
  config: Record<string, unknown>
  created_at: string
  document_count: number
}

export interface IngestJob {
  id: number
  document_id: number
  status: JobStatus
  stage: string | null
  progress: number
  message: string | null
  cancel_requested: boolean
  stats: Record<string, number>
  started_at: string | null
  finished_at: string | null
}

export interface KbDocument {
  id: number
  kb_id: number
  filename: string
  file_type: string
  file_size: number
  status: DocumentStatus
  chunk_count: number
  page_count: number | null
  created_at: string
  latest_job: IngestJob | null
}
