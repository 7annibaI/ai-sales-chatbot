'use client';

import { useState } from 'react';
import ReactMarkdown from 'react-markdown';

interface Source {
  title: string;
  source_name: string;
  url?: string;
  page_or_time?: string;
  excerpt: string;
}

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  confidence?: string;
  refusalReason?: string;
  sessionId?: string;
}

interface Props {
  message: Message;
  onFeedback: (sessionId: string, rating: number) => void;
}

export default function MessageBubble({ message, onFeedback }: Props) {
  const [showSources, setShowSources] = useState(false);
  const [feedbackGiven, setFeedbackGiven] = useState(false);

  const handleFeedback = (rating: number) => {
    if (message.sessionId) {
      onFeedback(message.sessionId, rating);
      setFeedbackGiven(true);
    }
  };

  if (message.role === 'user') {
    return (
      <div className="flex justify-end animate-fade-in">
        <div className="bg-emerald-600 text-white rounded-lg px-4 py-3 max-w-[70%]">
          <p className="whitespace-pre-wrap">{message.content}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex justify-start animate-fade-in">
      <div className="bg-gray-100 rounded-lg px-4 py-3 max-w-[80%]">
        {/* Answer */}
        <div className="prose prose-sm max-w-none text-right">
          <ReactMarkdown>{message.content}</ReactMarkdown>
        </div>

        {/* Confidence Badge */}
        {message.confidence && (
          <div className="mt-3">
            <span
              className={`inline-block text-xs px-2 py-1 rounded ${
                message.confidence === 'HIGH'
                  ? 'bg-green-100 text-green-800'
                  : message.confidence === 'MEDIUM'
                  ? 'bg-yellow-100 text-yellow-800'
                  : 'bg-red-100 text-red-800'
              }`}
            >
              {message.confidence === 'HIGH'
                ? 'ثقة عالية'
                : message.confidence === 'MEDIUM'
                ? 'ثقة متوسطة'
                : 'ثقة منخفضة'}
            </span>
          </div>
        )}

        {/* Sources */}
        {message.sources && message.sources.length > 0 && (
          <div className="mt-4 border-t border-gray-300 pt-3">
            <button
              onClick={() => setShowSources(!showSources)}
              className="text-sm text-emerald-700 hover:text-emerald-900 font-medium flex items-center"
            >
              <svg
                className={`w-4 h-4 ml-1 transition-transform ${
                  showSources ? 'rotate-180' : ''
                }`}
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M19 9l-7 7-7-7"
                />
              </svg>
              عرض المصادر ({message.sources.length})
            </button>

            {showSources && (
              <div className="mt-3 space-y-2">
                {message.sources.map((source, idx) => (
                  <div
                    key={idx}
                    className="bg-white rounded p-3 text-sm border border-gray-200"
                  >
                    <div className="font-semibold text-gray-800">
                      {source.title}
                    </div>
                    <div className="text-gray-600 text-xs mt-1">
                      {source.source_name}
                      {source.page_or_time && ` - ${source.page_or_time}`}
                    </div>
                    {source.url && (
                      <a
                        href={source.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-emerald-600 hover:underline text-xs mt-1 inline-block"
                      >
                        رابط المصدر ↗
                      </a>
                    )}
                    <div className="text-gray-500 text-xs mt-2 border-t border-gray-200 pt-2">
                      {source.excerpt}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Disclaimer */}
        <div className="mt-3 text-xs text-gray-500 border-t border-gray-300 pt-2">
          تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.
        </div>

        {/* Feedback Buttons */}
        {message.sessionId && !feedbackGiven && (
          <div className="mt-3 flex items-center space-x-3 space-x-reverse">
            <span className="text-xs text-gray-600">هل كانت الإجابة مفيدة؟</span>
            <button
              onClick={() => handleFeedback(1)}
              className="text-lg hover:scale-110 transition-transform"
              title="مفيدة"
            >
              👍
            </button>
            <button
              onClick={() => handleFeedback(-1)}
              className="text-lg hover:scale-110 transition-transform"
              title="غير مفيدة"
            >
              👎
            </button>
          </div>
        )}

        {feedbackGiven && (
          <div className="mt-3 text-xs text-green-600">
            شكراً على ملاحظاتك!
          </div>
        )}
      </div>
    </div>
  );
}
