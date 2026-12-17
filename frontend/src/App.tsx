import React, { useEffect, useState } from 'react'
import { MessageSquare, Mic, ScanSearch, Video, Send } from 'lucide-react'
import {
  createLipsyncVideo,
  detectObjectsOnPhoto,
  fetchHealth,
  fetchModels,
  normalizeSpeechText,
  sendChat,
  transcribeAudio,
} from './services/api'
import type { ChatMessage, LipsyncJobResult, ModelOption, PanelTab, VisionDetectionResult } from './types/panel'

function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => {
      const result = String(reader.result || '')
      resolve(result.includes(',') ? result.split(',', 2)[1] : result)
    }
    reader.onerror = () => reject(new Error('Не удалось прочитать файл'))
    reader.readAsDataURL(file)
  })
}

export const App: React.FC = () => {
  const [tab, setTab] = useState<PanelTab>('chat')
  const [status, setStatus] = useState<string>('checking')
  const [models, setModels] = useState<ModelOption[]>([])
  const [selectedModel, setSelectedModel] = useState<string>('rag_lab')

  // Chat + RAG state
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [prompt, setPrompt] = useState('')
  const [chatBusy, setChatBusy] = useState(false)

  // Voice state
  const [audioFile, setAudioFile] = useState<File | null>(null)
  const [transcript, setTranscript] = useState('')
  const [ttsInput, setTtsInput] = useState('Модель RTX 4070 с 12 GB видеопамяти обрабатывает API-запросы локально.')
  const [ttsPrepared, setTtsPrepared] = useState<string>('')

  // Vision YOLO state
  const [photoBase64, setPhotoBase64] = useState('')
  const [visionPrompt, setVisionPrompt] = useState('Найди машины и людей на фото')
  const [visionResult, setVisionResult] = useState<VisionDetectionResult | null>(null)

  // Lipsync state
  const [lipsyncText, setLipsyncText] = useState('Привет! Это демонстрация генерации видео с синхронизацией губ.')
  const [lipsyncResult, setLipsyncResult] = useState<LipsyncJobResult | null>(null)
  const [errorMsg, setErrorMsg] = useState('')

  useEffect(() => {
    fetchHealth()
      .then((h) => setStatus(h.status))
      .catch(() => setStatus('offline'))
    fetchModels().then((list) => {
      setModels(list)
      if (list.length > 0) setSelectedModel(list[0].id)
    })
  }, [])

  const handleSendChat = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!prompt.trim() || chatBusy) return
    setErrorMsg('')
    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: 'user', content: prompt.trim() }
    const nextMessages = [...messages, userMsg]
    setMessages(nextMessages)
    setPrompt('')
    setChatBusy(true)
    try {
      const reply = await sendChat(
        nextMessages.map((m) => ({ role: m.role, content: m.content })),
        selectedModel,
      )
      setMessages([
        ...nextMessages,
        { id: crypto.randomUUID(), role: 'assistant', content: reply.content, sources: reply.sources },
      ])
    } catch (err) {
      setErrorMsg(String(err))
    } finally {
      setChatBusy(false)
    }
  }

  const handleTranscribe = async () => {
    if (!audioFile) return
    setErrorMsg('')
    try {
      const res = await transcribeAudio(audioFile)
      setTranscript(res.text)
    } catch (err) {
      setErrorMsg(String(err))
    }
  }

  const handlePrepareTts = async () => {
    setErrorMsg('')
    try {
      const res = await normalizeSpeechText(ttsInput)
      setTtsPrepared(`${res.tts_text} (чанков: ${res.chunks.length})`)
    } catch (err) {
      setErrorMsg(String(err))
    }
  }

  const handleDetect = async () => {
    if (!photoBase64) return
    setErrorMsg('')
    try {
      const res = await detectObjectsOnPhoto(photoBase64, visionPrompt)
      setVisionResult(res)
    } catch (err) {
      setErrorMsg(String(err))
    }
  }

  const handleLipsync = async () => {
    setErrorMsg('')
    try {
      const res = await createLipsyncVideo(lipsyncText)
      setLipsyncResult(res)
    } catch (err) {
      setErrorMsg(String(err))
    }
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#faf9f5] text-zinc-900">
      <header className="border-b border-zinc-200 bg-white px-6 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span className="font-semibold text-lg tracking-tight">AI Web Panel</span>
          <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800">
            {status}
          </span>
        </div>
        <nav className="flex gap-2">
          {[
            { id: 'chat', label: 'Чат + RAG', icon: MessageSquare },
            { id: 'voice', label: 'Голос STT/TTS', icon: Mic },
            { id: 'vision', label: 'Детекция YOLO', icon: ScanSearch },
            { id: 'lipsync', label: 'Видео Lipsync', icon: Video },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              onClick={() => setTab(id as PanelTab)}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-sm font-medium transition ${
                tab === id
                  ? 'bg-emerald-600 text-white'
                  : 'bg-zinc-100 text-zinc-700 hover:bg-zinc-200'
              }`}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </nav>
      </header>

      {errorMsg && (
        <div className="mx-auto mt-3 max-w-4xl w-full px-4 py-2 rounded-lg bg-red-50 border border-red-200 text-red-700 text-sm">
          {errorMsg}
        </div>
      )}

      <main className="flex-1 max-w-4xl w-full mx-auto p-6">
        {tab === 'chat' && (
          <section className="space-y-4">
            <div className="flex items-center justify-between">
              <h1 className="text-xl font-semibold">Локальный чат и RAG-поиск</h1>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="border border-zinc-300 rounded-lg px-3 py-1.5 text-sm bg-white"
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="border border-zinc-200 rounded-xl bg-white p-4 min-h-[340px] space-y-3">
              {messages.length === 0 && (
                <p className="text-sm text-zinc-500">Задайте вопрос локальной LLM или базе знаний RAG.</p>
              )}
              {messages.map((m) => (
                <div
                  key={m.id}
                  className={`p-3 rounded-lg text-sm ${
                    m.role === 'user' ? 'bg-emerald-50 ml-8' : 'bg-zinc-50 mr-8 border border-zinc-200'
                  }`}
                >
                  <div className="font-medium text-xs text-zinc-500 mb-1">
                    {m.role === 'user' ? 'Вы' : 'Ассистент'}
                  </div>
                  <div className="whitespace-pre-wrap">{m.content}</div>
                  {m.sources && m.sources.length > 0 && (
                    <div className="mt-2 pt-2 border-t border-zinc-200 text-xs text-zinc-600 space-y-1">
                      <div className="font-medium">Источники:</div>
                      {m.sources.map((s, idx) => (
                        <div key={idx}>
                          {idx + 1}. {s.title} (chunk={s.chunk}, dist={s.distance.toFixed(4)})
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <form onSubmit={handleSendChat} className="flex gap-2">
              <input
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Введите сообщение..."
                className="flex-1 border border-zinc-300 rounded-xl px-4 py-2.5 text-sm bg-white"
              />
              <button
                type="submit"
                disabled={chatBusy}
                className="px-4 py-2.5 rounded-xl bg-emerald-600 text-white text-sm font-medium flex items-center gap-1.5 disabled:opacity-50"
              >
                <Send size={15} />
                Отправить
              </button>
            </form>
          </section>
        )}

        {tab === 'voice' && (
          <section className="space-y-6 bg-white border border-zinc-200 rounded-xl p-6">
            <div>
              <h2 className="text-lg font-semibold mb-2">Распознавание речи (STT — faster-whisper)</h2>
              <div className="flex items-center gap-3">
                <input
                  type="file"
                  accept="audio/*"
                  onChange={(e) => setAudioFile(e.target.files?.[0] || null)}
                  className="text-sm"
                />
                <button
                  onClick={handleTranscribe}
                  className="px-4 py-2 rounded-lg bg-emerald-600 text-white text-sm font-medium"
                >
                  Распознать
                </button>
              </div>
              {transcript && <p className="mt-3 p-3 bg-zinc-50 rounded-lg text-sm">{transcript}</p>}
            </div>

            <div className="border-t border-zinc-200 pt-5">
              <h2 className="text-lg font-semibold mb-2">Подготовка текста для синтеза речи (TTS)</h2>
              <textarea
                value={ttsInput}
                onChange={(e) => setTtsInput(e.target.value)}
                rows={3}
                className="w-full border border-zinc-300 rounded-lg p-3 text-sm"
              />
              <button
                onClick={handlePrepareTts}
                className="mt-2 px-4 py-2 rounded-lg bg-zinc-900 text-white text-sm font-medium"
              >
                Нормализовать для TTS
              </button>
              {ttsPrepared && <p className="mt-3 p-3 bg-zinc-50 rounded-lg text-sm">{ttsPrepared}</p>}
            </div>
          </section>
        )}

        {tab === 'vision' && (
          <section className="space-y-4 bg-white border border-zinc-200 rounded-xl p-6">
            <h2 className="text-lg font-semibold">Детекция объектов на фото (YOLO)</h2>
            <div className="flex flex-wrap gap-3 items-center">
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={async (e) => {
                  const f = e.target.files?.[0]
                  if (f) setPhotoBase64(await fileToBase64(f))
                }}
                className="text-sm"
              />
              <input
                value={visionPrompt}
                onChange={(e) => setVisionPrompt(e.target.value)}
                className="flex-1 min-w-[220px] border border-zinc-300 rounded-lg px-3 py-1.5 text-sm"
              />
              <button
                onClick={handleDetect}
                className="px-4 py-2 rounded-lg bg-emerald-600 text-white text-sm font-medium"
              >
                Найти объекты
              </button>
            </div>
            {visionResult && (
              <div className="space-y-3 pt-2">
                <p className="text-sm font-medium">
                  Найдено объектов: {visionResult.detections.length}
                </p>
                {visionResult.boxes_image && (
                  <img
                    src={`data:image/jpeg;base64,${visionResult.boxes_image}`}
                    alt="Результат детекции YOLO"
                    className="max-h-96 rounded-lg border border-zinc-200"
                  />
                )}
              </div>
            )}
          </section>
        )}

        {tab === 'lipsync' && (
          <section className="space-y-4 bg-white border border-zinc-200 rounded-xl p-6">
            <h2 className="text-lg font-semibold">Генерация видео с синхронизацией губ (Lipsync)</h2>
            <textarea
              value={lipsyncText}
              onChange={(e) => setLipsyncText(e.target.value)}
              rows={3}
              className="w-full border border-zinc-300 rounded-lg p-3 text-sm"
            />
            <button
              onClick={handleLipsync}
              className="px-4 py-2 rounded-lg bg-emerald-600 text-white text-sm font-medium"
            >
              Создать lipsync-видео
            </button>
            {lipsyncResult && (
              <div className="p-3 bg-zinc-50 rounded-lg text-sm space-y-2">
                <div>Задача: {lipsyncResult.job_id} ({lipsyncResult.state})</div>
                {lipsyncResult.video_url && (
                  <video src={lipsyncResult.video_url} controls className="max-h-80 rounded-lg" />
                )}
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  )
}

export default App
