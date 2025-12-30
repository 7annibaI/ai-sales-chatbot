'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { AlertTriangle, ArrowRight, Loader2 } from 'lucide-react'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface FailedQuestion {
  id: number
  session_id: string | null
  question: string
  reason: string
  confidence_score: number | null
  created_at: string
  resolved: string | null
  resolution_note: string | null
}

export default function FailuresPage() {
  const [failures, setFailures] = useState<FailedQuestion[]>([])
  const [isLoading, setIsLoading] = useState(true)
  const router = useRouter()

  const getToken = () => {
    if (typeof window !== 'undefined') {
      return localStorage.getItem('admin_token')
    }
    return null
  }

  const fetchWithAuth = async (url: string, options: RequestInit = {}) => {
    const token = getToken()
    if (!token) {
      router.push('/admin/login')
      throw new Error('Not authenticated')
    }

    const response = await fetch(url, {
      ...options,
      headers: {
        ...options.headers,
        'Authorization': `Bearer ${token}`
      }
    })

    if (response.status === 401 || response.status === 403) {
      localStorage.removeItem('admin_token')
      router.push('/admin/login')
      throw new Error('Session expired')
    }

    return response
  }

  useEffect(() => {
    const loadFailures = async () => {
      try {
        const response = await fetchWithAuth(`${API_URL}/admin/failures`)
        if (response.ok) {
          setFailures(await response.json())
        }
      } catch (error) {
        console.error('Failed to load failures:', error)
      } finally {
        setIsLoading(false)
      }
    }

    loadFailures()
  }, [])

  const getReasonLabel = (reason: string) => {
    const labels: Record<string, string> = {
      no_match: 'لا توجد نتائج',
      low_confidence: 'ثقة منخفضة',
      safety_filter: 'فلتر الأمان'
    }
    return labels[reason] || reason
  }

  const getReasonColor = (reason: string) => {
    const colors: Record<string, string> = {
      no_match: 'bg-gray-100 text-gray-700',
      low_confidence: 'bg-amber-100 text-amber-700',
      safety_filter: 'bg-red-100 text-red-700'
    }
    return colors[reason] || 'bg-gray-100 text-gray-700'
  }

  if (isLoading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-primary-600" />
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white shadow-sm border-b">
        <div className="max-w-7xl mx-auto px-4 py-4">
          <div className="flex items-center gap-4">
            <a href="/admin" className="text-gray-500 hover:text-gray-700">
              <ArrowRight className="w-5 h-5" />
            </a>
            <div>
              <h1 className="text-xl font-bold text-gray-800">الأسئلة الفاشلة</h1>
              <p className="text-sm text-gray-500">الأسئلة التي لم يتم العثور على إجابة لها</p>
            </div>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-8">
        {failures.length === 0 ? (
          <div className="bg-white rounded-xl shadow-sm p-12 text-center">
            <AlertTriangle className="w-16 h-16 mx-auto mb-4 text-gray-300" />
            <h2 className="text-xl font-semibold text-gray-700 mb-2">لا توجد أسئلة فاشلة</h2>
            <p className="text-gray-500">جميع الأسئلة تمت الإجابة عليها بنجاح</p>
          </div>
        ) : (
          <div className="bg-white rounded-xl shadow-sm overflow-hidden">
            <div className="px-6 py-4 border-b flex items-center justify-between">
              <h2 className="text-lg font-semibold text-gray-800">
                الأسئلة ({failures.length})
              </h2>
            </div>
            
            <div className="divide-y">
              {failures.map((failure) => (
                <div key={failure.id} className="p-6">
                  <div className="flex items-start justify-between gap-4">
                    <div className="flex-1">
                      <p className="text-gray-800 font-medium arabic-text">
                        {failure.question}
                      </p>
                      <div className="flex items-center gap-3 mt-2">
                        <span className={`px-2 py-1 rounded-full text-xs ${getReasonColor(failure.reason)}`}>
                          {getReasonLabel(failure.reason)}
                        </span>
                        <span className="text-xs text-gray-400">
                          {new Date(failure.created_at).toLocaleDateString('ar-SA', {
                            year: 'numeric',
                            month: 'long',
                            day: 'numeric',
                            hour: '2-digit',
                            minute: '2-digit'
                          })}
                        </span>
                        {failure.confidence_score !== null && (
                          <span className="text-xs text-gray-400">
                            درجة الثقة: {(failure.confidence_score * 100).toFixed(0)}%
                          </span>
                        )}
                      </div>
                    </div>
                    {failure.resolved && (
                      <span className="px-2 py-1 bg-green-100 text-green-700 rounded-full text-xs">
                        تم الحل
                      </span>
                    )}
                  </div>
                  {failure.resolution_note && (
                    <div className="mt-3 p-3 bg-gray-50 rounded-lg text-sm text-gray-600">
                      {failure.resolution_note}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
