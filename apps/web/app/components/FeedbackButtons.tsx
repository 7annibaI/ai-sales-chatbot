'use client'

import { useState } from 'react'

interface FeedbackButtonsProps {
  messageId: string
  onFeedback: (rating: number, messageId: string, note?: string) => void
}

export default function FeedbackButtons({ messageId, onFeedback }: FeedbackButtonsProps) {
  const [showNote, setShowNote] = useState(false)
  const [note, setNote] = useState('')
  const [submitted, setSubmitted] = useState(false)

  const handleFeedback = (rating: number) => {
    if (rating === -1 && !submitted) {
      setShowNote(true)
    } else {
      onFeedback(rating, messageId, note || undefined)
      setSubmitted(true)
      setShowNote(false)
    }
  }

  if (submitted) {
    return (
      <div className="mt-2 text-sm text-gray-500">
        شكراً لك على التقييم
      </div>
    )
  }

  return (
    <div className="mt-2">
      <div className="flex items-center gap-4">
        <button
          onClick={() => handleFeedback(1)}
          className="text-2xl hover:scale-110 transition-transform"
          title="مفيد"
        >
          👍
        </button>
        <button
          onClick={() => handleFeedback(-1)}
          className="text-2xl hover:scale-110 transition-transform"
          title="غير مفيد"
        >
          👎
        </button>
      </div>
      
      {showNote && (
        <div className="mt-2">
          <textarea
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="ما الذي يمكن تحسينه؟ (اختياري)"
            className="w-full px-3 py-2 border border-gray-300 rounded text-sm"
            rows={2}
            dir="rtl"
          />
          <div className="mt-2 flex gap-2">
            <button
              onClick={() => {
                onFeedback(-1, messageId, note || undefined)
                setSubmitted(true)
                setShowNote(false)
              }}
              className="px-4 py-1 bg-blue-600 text-white rounded text-sm hover:bg-blue-700"
            >
              إرسال
            </button>
            <button
              onClick={() => {
                setShowNote(false)
                setNote('')
              }}
              className="px-4 py-1 bg-gray-300 text-gray-700 rounded text-sm hover:bg-gray-400"
            >
              إلغاء
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
