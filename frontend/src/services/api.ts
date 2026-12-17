import type { LipsyncJobResult, ModelOption, RagSource, VisionDetectionResult } from '../types/panel'

async function readApiError(res: Response): Promise<string> {
  const text = await res.text()
  try {
    const parsed = JSON.parse(text)
    if (parsed?.error?.message) return String(parsed.error.message)
  } catch {
    // plain text fallback
  }
  return text || `HTTP ${res.status}`
}

export async function fetchHealth(): Promise<{ status: string; default_model: string }> {
  const res = await fetch('/api/health')
  if (!res.ok) throw new Error('Backend unavailable')
  return res.json()
}

export async function fetchModels(): Promise<ModelOption[]> {
  try {
    const res = await fetch('/api/models')
    if (res.ok) {
      const payload = await res.json()
      return payload.data || []
    }
  } catch {
    // Fallback list when backend is offline
  }
  return [
    { id: 'rag_lab', name: 'RAG Lab (Контекст)' },
    { id: 'qwen3:14b', name: 'qwen3:14b' },
  ]
}

export async function sendChat(
  messages: Array<{ role: string; content: string }>,
  model: string,
): Promise<{ content: string; sources?: RagSource[] }> {
  if (model === 'rag_lab') {
    const lastQuestion = messages[messages.length - 1]?.content || ''
    const res = await fetch('/api/rag/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: lastQuestion, top_k: 4 }),
    })
    if (!res.ok) throw new Error(await readApiError(res))
    const data = await res.json()
    return { content: data.answer, sources: data.sources }
  }

  const res = await fetch('/api/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model, messages }),
  })
  if (!res.ok) throw new Error(await readApiError(res))
  const data = await res.json()
  return { content: data.choices?.[0]?.message?.content || '' }
}

export async function transcribeAudio(file: File): Promise<{ text: string; language?: string }> {
  const form = new FormData()
  form.append('audio', file)
  const res = await fetch('/api/voice/transcribe', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}

export async function normalizeSpeechText(text: string): Promise<{ tts_text: string; chunks: string[] }> {
  const res = await fetch('/api/voice/prepare', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, normalize: true }),
  })
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}

export async function detectObjectsOnPhoto(
  imageBase64: string,
  text: string,
): Promise<VisionDetectionResult> {
  const res = await fetch('/api/vision/detect', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: imageBase64, text }),
  })
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}

export async function createLipsyncVideo(
  text: string,
  portraitId = 'default_portrait',
): Promise<LipsyncJobResult> {
  const res = await fetch('/api/lipsync/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, portrait: portraitId }),
  })
  if (!res.ok) throw new Error(await readApiError(res))
  return res.json()
}
