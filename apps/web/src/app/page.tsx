'use client'

import { useState, useRef, useEffect } from 'react'
import { Send, ThumbsUp, ThumbsDown, ChevronDown, ChevronUp, BookOpen, AlertCircle } from 'lucide-react'

interface Source {
  title: string
  source_name: string
  url: string | null
  page_or_time: string | null
  excerpt: string
  relevance_score: number | null
}

interface ChatMessage {
  id: string
  type: 'user' | 'assistant'
  content: string
  sources?: Source[]
  confidence?: 'HIGH' | 'MEDIUM' | 'LOW'
  disclaimer?: string
  refusal_reason?: string | null
  showSources?: boolean
  showExcerpts?: boolean
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

export default function ChatPage() {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [sessionId] = useState(() => `session-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`)
  const messagesEndRef = useRef<HTMLDivElement>(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!input.trim() || isLoading) return

    const userMessage: ChatMessage = {
      id: `user-${Date.now()}`,
      type: 'user',
      content: input.trim()
    }

    setMessages(prev => [...prev, userMessage])
    setInput('')
    setIsLoading(true)

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          message: userMessage.content,
          session_id: sessionId
        })
      })

      if (!response.ok) {
        throw new Error('Failed to get response')
      }

      const data = await response.json()

      const assistantMessage: ChatMessage = {
        id: `assistant-${Date.now()}`,
        type: 'assistant',
        content: data.answer_ar,
        sources: data.sources,
        confidence: data.confidence,
        disclaimer: data.disclaimer,
        refusal_reason: data.refusal_reason,
        showSources: false,
        showExcerpts: false
      }

      setMessages(prev => [...prev, assistantMessage])
    } catch (error) {
      console.error('Chat error:', error)
      const errorMessage: ChatMessage = {
        id: `error-${Date.now()}`,
        type: 'assistant',
        content: 'عذراً، حدث خطأ أثناء معالجة سؤالك. يرجى المحاولة مرة أخرى.',
        confidence: 'LOW'
      }
      setMessages(prev => [...prev, errorMessage])
    } finally {
      setIsLoading(false)
    }
  }

  const handleFeedback = async (messageId: string, rating: 'positive' | 'negative') => {
    const message = messages.find(m => m.id === messageId)
    if (!message) return

    try {
      await fetch(`${API_URL}/feedback`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          session_id: sessionId,
          message: message.content,
          rating
        })
      })
    } catch (error) {
      console.error('Feedback error:', error)
    }
  }

  const toggleSources = (messageId: string) => {
    setMessages(prev => prev.map(m => 
      m.id === messageId ? { ...m, showSources: !m.showSources } : m
    ))
  }

  const toggleExcerpts = (messageId: string) => {
    setMessages(prev => prev.map(m => 
      m.id === messageId ? { ...m, showExcerpts: !m.showExcerpts } : m
    ))
  }

  const getConfidenceBadge = (confidence: string) => {
    const colors = {
      HIGH: 'bg-green-100 text-green-800',
      MEDIUM: 'bg-yellow-100 text-yellow-800',
      LOW: 'bg-red-100 text-red-800'
    }
    const labels = {
      HIGH: 'ثقة عالية',
      MEDIUM: 'ثقة متوسطة',
      LOW: 'ثقة منخفضة'
    }
    return (
      <span className={`px-2 py-1 rounded-full text-xs font-medium ${colors[confidence as keyof typeof colors]}`}>
        {labels[confidence as keyof typeof labels]}
      </span>
    )
  }

  return (
    <div className="flex flex-col h-screen max-w-4xl mx-auto">
      {/* Header */}
      <header className="bg-white shadow-sm border-b px-4 py-3">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-bold text-primary-700">فتوى AI</h1>
            <p className="text-sm text-gray-500">مساعد البحث في فتاوى الشيخ أحمد الخليلي</p>
          </div>
          <a 
            href="/admin/login" 
            className="text-sm text-gray-500 hover:text-primary-600 transition-colors"
          >
            لوحة التحكم
          </a>
        </div>
      </header>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.length === 0 && (
          <div className="text-center py-12">
            <BookOpen className="w-16 h-16 mx-auto text-primary-300 mb-4" />
            <h2 className="text-xl font-semibold text-gray-700 mb-2">مرحباً بك في فتوى AI</h2>
            <p className="text-gray-500 max-w-md mx-auto">
              اسأل عن أي مسألة شرعية وسأبحث لك في فتاوى سماحة الشيخ أحمد بن حمد الخليلي
            </p>
            <div className="mt-6 space-y-2">
              <p className="text-sm text-gray-400">أمثلة على الأسئلة:</p>
              <div className="flex flex-wrap gap-2 justify-center">
                {['ما حكم صلاة المسافر؟', 'متى تجب الزكاة؟', 'ما شروط التوبة؟'].map((q, i) => (
                  <button
                    key={i}
                    onClick={() => setInput(q)}
                    className="px-3 py-1.5 bg-white border rounded-full text-sm text-gray-600 hover:border-primary-400 hover:text-primary-600 transition-colors"
                  >
                    {q}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {messages.map((message) => (
          <div
            key={message.id}
            className={`message-animate flex ${message.type === 'user' ? 'justify-start' : 'justify-end'}`}
          >
            <div
              className={`max-w-[85%] rounded-2xl p-4 ${
                message.type === 'user'
                  ? 'bg-primary-600 text-white rounded-br-sm'
                  : 'bg-white shadow-md rounded-bl-sm'
              }`}
            >
              <p className="arabic-text whitespace-pre-wrap">{message.content}</p>

              {message.type === 'assistant' && (
                <div className="mt-3 space-y-2">
                  {/* Confidence Badge */}
                  {message.confidence && (
                    <div className="flex items-center gap-2">
                      {getConfidenceBadge(message.confidence)}
                    </div>
                  )}

                  {/* Sources Toggle */}
                  {message.sources && message.sources.length > 0 && (
                    <div className="border-t pt-2 mt-2">
                      <button
                        onClick={() => toggleSources(message.id)}
                        className="flex items-center gap-1 text-sm text-primary-600 hover:text-primary-700"
                      >
                        <BookOpen className="w-4 h-4" />
                        عرض المصادر ({message.sources.length})
                        {message.showSources ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                      </button>

                      {message.showSources && (
                        <div className="mt-2 space-y-2">
                          {message.sources.map((source, idx) => (
                            <div key={idx} className="bg-gray-50 rounded-lg p-3 text-sm">
                              <div className="font-medium text-gray-800">{source.title}</div>
                              <div className="text-gray-500 text-xs mt-1">
                                {source.source_name}
                                {source.page_or_time && ` - ${source.page_or_time}`}
                              </div>
                            </div>
                          ))}

                          <button
                            onClick={() => toggleExcerpts(message.id)}
                            className="text-xs text-gray-500 hover:text-gray-700"
                          >
                            {message.showExcerpts ? 'إخفاء المقتطفات' : 'عرض المقتطفات'}
                          </button>

                          {message.showExcerpts && (
                            <div className="space-y-2">
                              {message.sources.map((source, idx) => (
                                <div key={idx} className="bg-gray-100 rounded p-2 text-xs text-gray-600">
                                  {source.excerpt}
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Disclaimer */}
                  {message.disclaimer && (
                    <div className="flex items-start gap-2 bg-amber-50 rounded-lg p-2 mt-2">
                      <AlertCircle className="w-4 h-4 text-amber-600 flex-shrink-0 mt-0.5" />
                      <p className="text-xs text-amber-700">{message.disclaimer}</p>
                    </div>
                  )}

                  {/* Feedback Buttons */}
                  <div className="flex items-center gap-2 pt-2 border-t mt-2">
                    <span className="text-xs text-gray-400">هل كانت الإجابة مفيدة؟</span>
                    <button
                      onClick={() => handleFeedback(message.id, 'positive')}
                      className="p-1.5 rounded-full hover:bg-green-100 text-gray-400 hover:text-green-600 transition-colors"
                    >
                      <ThumbsUp className="w-4 h-4" />
                    </button>
                    <button
                      onClick={() => handleFeedback(message.id, 'negative')}
                      className="p-1.5 rounded-full hover:bg-red-100 text-gray-400 hover:text-red-600 transition-colors"
                    >
                      <ThumbsDown className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        ))}

        {isLoading && (
          <div className="flex justify-end">
            <div className="bg-white shadow-md rounded-2xl rounded-bl-sm p-4">
              <div className="flex gap-1">
                <div className="loading-dot w-2 h-2 bg-primary-400 rounded-full"></div>
                <div className="loading-dot w-2 h-2 bg-primary-400 rounded-full"></div>
                <div className="loading-dot w-2 h-2 bg-primary-400 rounded-full"></div>
              </div>
            </div>
          </div>
        )}

        <div ref={messagesEndRef} />
      </div>

      {/* Input Area */}
      <div className="border-t bg-white p-4">
        <form onSubmit={handleSubmit} className="flex gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="اكتب سؤالك هنا..."
            className="flex-1 border rounded-full px-4 py-3 focus:outline-none focus:ring-2 focus:ring-primary-400 focus:border-transparent"
            disabled={isLoading}
          />
          <button
            type="submit"
            disabled={!input.trim() || isLoading}
            className="bg-primary-600 text-white rounded-full p-3 hover:bg-primary-700 disabled:bg-gray-300 disabled:cursor-not-allowed transition-colors"
          >
            <Send className="w-5 h-5 rotate-180" />
          </button>
        </form>
      </div>
    </div>
  )
}
