/**
 * Shared types for Futwa AI
 */

export type ConfidenceLevel = 'HIGH' | 'MEDIUM' | 'LOW'

export type FatwaCategory = 
  | 'worship'
  | 'transactions'
  | 'family'
  | 'ethics'
  | 'beliefs'
  | 'general'

export type FeedbackRating = 'positive' | 'negative'

export interface Source {
  title: string
  source_name: string
  url: string | null
  page_or_time: string | null
  excerpt: string
  relevance_score: number | null
}

export interface ChatRequest {
  message: string
  session_id?: string
}

export interface ChatResponse {
  answer_ar: string
  sources: Source[]
  confidence: ConfidenceLevel
  disclaimer: string
  refusal_reason: string | null
  session_id?: string
}

export interface FeedbackRequest {
  session_id?: string
  message: string
  rating: FeedbackRating
  note?: string
}

export interface FeedbackResponse {
  success: boolean
  message: string
}

export interface LoginRequest {
  email: string
  password: string
}

export interface LoginResponse {
  token: string
  token_type: string
  expires_in: number
}

export interface FatwaListItem {
  id: number
  title: string
  title_ar: string | null
  category: FatwaCategory
  source_name: string
  source_type: string
  created_at: string
  chunks_count: number
}

export interface FatwaChunk {
  id: number
  chunk_index: number
  content: string
  vector_id: string | null
}

export interface FatwaDetail extends Omit<FatwaListItem, 'chunks_count'> {
  content: string
  url: string | null
  page_or_time: string | null
  updated_at: string
  chunks: FatwaChunk[]
}

export interface FailedQuestion {
  id: number
  session_id: string | null
  question: string
  reason: string
  confidence_score: number | null
  created_at: string
  resolved: string | null
  resolution_note: string | null
}

export interface Stats {
  fatwas_count: number
  chunks_count: number
  vector_chunks: number
  unresolved_failures: number
  embedding_model: string
}
