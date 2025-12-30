'use client'

interface ChatMessageProps {
  message: {
    id: string
    role: 'user' | 'assistant'
    content: string
    confidence?: 'HIGH' | 'MEDIUM' | 'LOW'
    refusal_reason?: string
  }
}

export default function ChatMessage({ message }: ChatMessageProps) {
  const isUser = message.role === 'user'

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-[80%] rounded-lg p-4 ${
          isUser
            ? 'bg-green-600 text-white'
            : 'bg-gray-100 text-gray-800'
        }`}
      >
        <p className="whitespace-pre-wrap">{message.content}</p>
        {!isUser && message.confidence && (
          <div className="mt-2 text-xs opacity-75">
            <span className="inline-block px-2 py-1 bg-white bg-opacity-20 rounded">
              الثقة: {message.confidence === 'HIGH' ? 'عالية' : message.confidence === 'MEDIUM' ? 'متوسطة' : 'منخفضة'}
            </span>
          </div>
        )}
        {message.refusal_reason && (
          <div className="mt-2 text-xs text-yellow-600">
            سبب الرفض: {message.refusal_reason}
          </div>
        )}
      </div>
    </div>
  )
}
