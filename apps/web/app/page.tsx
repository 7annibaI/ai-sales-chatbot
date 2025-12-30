'use client';

import { useState, useRef, useEffect } from 'react';
import { chatWithBot, sendFeedback } from '@/lib/api';
import { Send, ThumbsUp, ThumbsDown, BookOpen, AlertTriangle } from 'lucide-react';
import clsx from 'clsx';

interface Source {
  title: string;
  source_name: string;
  url?: string;
  page_or_time?: string;
  excerpt: string;
  confidence?: number;
}

interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  confidence?: string;
  disclaimer?: string;
  sessionId?: string;
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [currentSessionId, setCurrentSessionId] = useState<string | undefined>(undefined);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;

    const userMessage = input;
    setInput('');
    setMessages(prev => [...prev, { role: 'user', content: userMessage }]);
    setIsLoading(true);

    try {
      const data = await chatWithBot(userMessage, currentSessionId);
      setCurrentSessionId(data.session_id);
      
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: data.answer_ar,
        sources: data.sources,
        confidence: data.confidence,
        disclaimer: data.disclaimer,
        sessionId: data.session_id
      }]);
    } catch (error) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: 'عذراً، حدث خطأ في الاتصال بالخادم. يرجى المحاولة لاحقاً.'
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="flex flex-col h-screen max-w-4xl mx-auto p-4">
      <header className="py-4 border-b border-gray-200 mb-4 text-center">
        <h1 className="text-2xl font-bold text-primary">فتاوى AI</h1>
        <p className="text-sm text-gray-500">مساعد بحث في فتاوى الشيخ أحمد الخليلي</p>
      </header>

      <div className="flex-1 overflow-y-auto space-y-6 pb-4">
        {messages.length === 0 && (
          <div className="text-center text-gray-400 mt-20">
            <BookOpen className="w-16 h-16 mx-auto mb-4 opacity-20" />
            <p>مرحباً بك. اسأل عن أي فتوى شرعية.</p>
          </div>
        )}
        
        {messages.map((msg, idx) => (
          <div key={idx} className={clsx(
            "flex flex-col max-w-[85%]",
            msg.role === 'user' ? "self-start bg-primary text-white rounded-tl-2xl rounded-tr-2xl rounded-bl-2xl ml-auto" : "self-end w-full"
          )}>
            <div className={clsx(
              "p-4 rounded-2xl",
              msg.role === 'user' ? "" : "bg-white border border-gray-200 shadow-sm"
            )}>
              <p className="whitespace-pre-wrap leading-relaxed">{msg.content}</p>
              
              {msg.role === 'assistant' && (
                <>
                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-4 border-t border-gray-100 pt-3">
                      <h4 className="text-sm font-semibold text-gray-700 mb-2 flex items-center gap-2">
                        <BookOpen size={16} /> المصادر:
                      </h4>
                      <div className="space-y-2">
                        {msg.sources.map((source, sIdx) => (
                          <details key={sIdx} className="group text-sm">
                            <summary className="cursor-pointer text-primary hover:underline list-none">
                              • {source.title} ({source.source_name} {source.page_or_time && `- ${source.page_or_time}`})
                            </summary>
                            <p className="text-gray-600 mt-1 mr-4 bg-gray-50 p-2 rounded text-xs">
                              "{source.excerpt}"
                            </p>
                          </details>
                        ))}
                      </div>
                    </div>
                  )}
                  
                  {msg.disclaimer && (
                    <div className="mt-3 text-xs text-gray-400 flex items-center gap-1 bg-yellow-50 p-2 rounded text-yellow-700">
                      <AlertTriangle size={12} />
                      {msg.disclaimer}
                    </div>
                  )}

                  <div className="mt-3 flex gap-2 justify-end">
                    <button 
                      onClick={() => sendFeedback(msg.sessionId!, msg.content, 'up')}
                      className="p-1 hover:bg-gray-100 rounded text-gray-400 hover:text-green-600 transition"
                    >
                      <ThumbsUp size={16} />
                    </button>
                    <button 
                      onClick={() => sendFeedback(msg.sessionId!, msg.content, 'down')}
                      className="p-1 hover:bg-gray-100 rounded text-gray-400 hover:text-red-600 transition"
                    >
                      <ThumbsDown size={16} />
                    </button>
                  </div>
                </>
              )}
            </div>
          </div>
        ))}
        <div ref={messagesEndRef} />
      </div>

      <form onSubmit={handleSubmit} className="mt-4 relative">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="اكتب سؤالك هنا..."
          className="w-full p-4 pl-12 rounded-xl border border-gray-300 focus:border-primary focus:ring-1 focus:ring-primary outline-none shadow-sm"
          disabled={isLoading}
        />
        <button 
          type="submit" 
          disabled={isLoading || !input.trim()}
          className="absolute left-3 top-1/2 -translate-y-1/2 p-2 bg-primary text-white rounded-lg hover:bg-teal-800 disabled:opacity-50 disabled:cursor-not-allowed transition"
        >
          <Send size={20} />
        </button>
      </form>
    </main>
  );
}
