'use client'

import { useState, useRef, useEffect } from 'react'
import { v4 as uuidv4 } from 'uuid'
import ChatMessage from './ChatMessage'
import SourceList from './SourceList'
import FeedbackButtons from './FeedbackButtons'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: Array<{
    title: string
    source_name: string
    url?: string
    page_or_time?: string
    excerpt: string
  }>
  confidence?: 'HIGH' | 'MEDIUM' | 'LOW'
  refusal_reason?: string
}

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

export default function ChatInterface() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [sessionId] = useState(() => uuidv4())
  const [showExcerpts, setShowExcerpts] = useState(false)
  const messagesEndRef = useRef<HTMLDivElement>(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const handleSend = async () => {
    if (!input.trim() || loading) return

    const userMessage: Message = {
      id: uuidv4(),
      role: 'user',
      content: input.trim()
    }

    setMessages(prev => [...prev, userMessage])
    setInput('')
    setLoading(true)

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

      const assistantMessage: Message = {
        id: uuidv4(),
        role: 'assistant',
        content: data.answer_ar,
        sources: data.sources,
        confidence: data.confidence,
        refusal_reason: data.refusal_reason
      }

      setMessages(prev => [...prev, assistantMessage])
    } catch (error) {
      const errorMessage: Message = {
        id: uuidv4(),
        role: 'assistant',
        content: 'عذراً، حدث خطأ في الاتصال. يرجى المحاولة مرة أخرى.'
      }
      setMessages(prev => [...prev, errorMessage])
    } finally {
      setLoading(false)
    }
  }

  const handleFeedback = async (rating: number, messageId: string, note?: string) => {
    const message = messages.find(m => m.id === messageId)
    if (!message || message.role !== 'user') return

    try {
      await fetch(`${API_URL}/feedback`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          session_id: sessionId,
          message: message.content,
          rating,
          note
        })
      })
    } catch (error) {
      console.error('Failed to submit feedback', error)
    }
  }

  return (
    <div className="max-w-4xl mx-auto">
      <div className="bg-white rounded-lg shadow-lg overflow-hidden">
        <div className="h-[600px] overflow-y-auto p-6 space-y-4">
          {messages.length === 0 && (
            <div className="text-center text-gray-500 py-12">
              <p className="text-lg mb-2">مرحباً بك في Futwa AI</p>
              <p className="text-sm">اطرح سؤالك حول فتاوى الشيخ أحمد الخليلي</p>
            </div>
          )}
          
          {messages.map((message) => (
            <div key={message.id}>
              <ChatMessage message={message} />
              {message.role === 'assistant' && message.sources && message.sources.length > 0 && (
                <div className="mt-2">
                  <SourceList sources={message.sources} showExcerpts={showExcerpts} />
                </div>
              )}
              {message.role === 'assistant' && (
                <FeedbackButtons
                  messageId={message.id}
                  onFeedback={handleFeedback}
                />
              )}
            </div>
          ))}
          
          {loading && (
            <div className="flex justify-start">
              <div className="bg-gray-100 rounded-lg p-4">
                <div className="flex space-x-2 space-x-reverse">
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce"></div>
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '0.1s' }}></div>
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }}></div>
                </div>
              </div>
            </div>
          )}
          
          <div ref={messagesEndRef} />
        </div>

        <div className="border-t p-4">
          <div className="flex gap-2">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={(e) => e.key === 'Enter' && handleSend()}
              placeholder="اكتب سؤالك هنا..."
              className="flex-1 px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-green-500"
              dir="rtl"
            />
            <button
              onClick={handleSend}
              disabled={loading || !input.trim()}
              className="px-6 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              إرسال
            </button>
          </div>
          <div className="mt-2 flex items-center gap-2">
            <label className="text-sm text-gray-600 flex items-center gap-2">
              <input
                type="checkbox"
                checked={showExcerpts}
                onChange={(e) => setShowExcerpts(e.target.checked)}
                className="rounded"
              />
              عرض المقتطفات المسترجعة
            </label>
          </div>
        </div>
      </div>
    </div>
  )
}
