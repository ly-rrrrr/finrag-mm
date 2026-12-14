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
  version: number
  stats: Record<string, unknown>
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
  version: number
  created_at: string
  updated_at: string | null
  latest_job: IngestJob | null
}

export interface Citation {
  index: number
  chunk_id: number
  parent_id: number | null
  document_id: number
  filename: string
  heading: string | null
  source_type: 'text' | 'table' | 'image'
  page_start: number | null
  page_end: number | null
  content: string
  context: string
  score: number
}

export interface Conversation {
  id: number
  kb_id: number
  title: string
  created_at: string
  updated_at: string
}

export interface ChatMessage {
  id: number
  role: 'user' | 'assistant'
  content: string
  citations: Citation[]
  stats: ChatStats
  created_at: string
}

/** 一轮检索：自适应补检时会有多轮 */
export interface RetrievalRound {
  queries: string[]
  candidates: number
  top_score: number | null
  retrieve_ms: number
  rerank_ms: number
}

export interface ChatStats {
  rounds?: RetrievalRound[]
  rewritten_query?: string
  [key: string]: unknown
}

export interface ChunkItem {
  id: number
  parent_id: number | null
  level: 'parent' | 'child'
  source_type: 'text' | 'table' | 'image'
  heading: string | null
  content: string
  page_start: number | null
  page_end: number | null
  image_sha256?: string | null
  context?: string | null
}

export interface ChunkPage {
  total: number
  counts: Record<string, number>
  items: ChunkItem[]
}
