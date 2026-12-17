export type PanelTab = 'chat' | 'voice' | 'vision' | 'lipsync'

export interface RagSource {
  title: string
  chunk: number
  distance: number
  excerpt?: string
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: RagSource[]
}

export interface ModelOption {
  id: string
  name: string
}

export interface DetectionItem {
  id: number
  category: string
  confidence: number
  box: number[]
}

export interface VisionDetectionResult {
  width: number
  height: number
  detections: DetectionItem[]
  counts: Record<string, number>
  boxes_image?: string
  masks_image?: string | null
  summary?: string
}

export interface LipsyncJobResult {
  job_id: string
  state: string
  video_url?: string
  duration_s?: number
  frames?: number
}
