'use client'

import { useState, useEffect } from 'react'
import { useRouter, useParams } from 'next/navigation'
import { ArrowRight, Loader2, Trash2, FileText, Database } from 'lucide-react'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Chunk {
  id: number
  chunk_index: number
  content: string
  vector_id: string | null
}

interface FatwaDetail {
  id: number
  title: string
  title_ar: string | null
  content: string
  category: string
  source_name: string
  source_type: string
  url: string | null
  page_or_time: string | null
  created_at: string
  updated_at: string
  chunks: Chunk[]
}

export default function FatwaDetailPage() {
  const [fatwa, setFatwa] = useState<FatwaDetail | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [isDeleting, setIsDeleting] = useState(false)
  const router = useRouter()
  const params = useParams()
  const id = params.id as string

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
    const loadFatwa = async () => {
      try {
        const response = await fetchWithAuth(`${API_URL}/admin/fatwas/${id}`)
        if (response.ok) {
          setFatwa(await response.json())
        } else if (response.status === 404) {
          router.push('/admin')
        }
      } catch (error) {
        console.error('Failed to load fatwa:', error)
      } finally {
        setIsLoading(false)
      }
    }

    loadFatwa()
  }, [id])

  const handleDelete = async () => {
    if (!confirm('هل أنت متأكد من حذف هذه الفتوى؟')) return

    setIsDeleting(true)
    try {
      const response = await fetchWithAuth(`${API_URL}/admin/fatwas/${id}`, {
        method: 'DELETE'
      })

      if (response.ok) {
        router.push('/admin')
      }
    } catch (error) {
      console.error('Failed to delete fatwa:', error)
    } finally {
      setIsDeleting(false)
    }
  }

  const getCategoryLabel = (category: string) => {
    const labels: Record<string, string> = {
      worship: 'العبادات',
      transactions: 'المعاملات',
      family: 'الأسرة',
      ethics: 'الأخلاق',
      beliefs: 'العقيدة',
      general: 'عام'
    }
    return labels[category] || category
  }

  if (isLoading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <Loader2 className="w-8 h-8 animate-spin text-primary-600" />
      </div>
    )
  }

  if (!fatwa) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <p className="text-gray-500">الفتوى غير موجودة</p>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white shadow-sm border-b">
        <div className="max-w-5xl mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <a href="/admin" className="text-gray-500 hover:text-gray-700">
                <ArrowRight className="w-5 h-5" />
              </a>
              <div>
                <h1 className="text-xl font-bold text-gray-800">
                  {fatwa.title_ar || fatwa.title}
                </h1>
                <div className="flex items-center gap-2 mt-1">
                  <span className="px-2 py-0.5 bg-gray-100 rounded-full text-xs">
                    {getCategoryLabel(fatwa.category)}
                  </span>
                  <span className="text-sm text-gray-500">{fatwa.source_name}</span>
                </div>
              </div>
            </div>
            <button
              onClick={handleDelete}
              disabled={isDeleting}
              className="flex items-center gap-2 text-red-600 hover:text-red-700 disabled:opacity-50"
            >
              {isDeleting ? (
                <Loader2 className="w-4 h-4 animate-spin" />
              ) : (
                <Trash2 className="w-4 h-4" />
              )}
              حذف
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-4 py-8 space-y-6">
        {/* Meta Info */}
        <div className="bg-white rounded-xl shadow-sm p-6">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
            <div>
              <p className="text-gray-500">نوع المصدر</p>
              <p className="font-medium">{fatwa.source_type}</p>
            </div>
            <div>
              <p className="text-gray-500">الصفحة/الوقت</p>
              <p className="font-medium">{fatwa.page_or_time || '-'}</p>
            </div>
            <div>
              <p className="text-gray-500">تاريخ الإضافة</p>
              <p className="font-medium">
                {new Date(fatwa.created_at).toLocaleDateString('ar-SA')}
              </p>
            </div>
            <div>
              <p className="text-gray-500">عدد الأجزاء</p>
              <p className="font-medium">{fatwa.chunks.length}</p>
            </div>
          </div>
          {fatwa.url && (
            <div className="mt-4 pt-4 border-t">
              <p className="text-gray-500 text-sm">الرابط</p>
              <a href={fatwa.url} target="_blank" className="text-primary-600 hover:underline text-sm">
                {fatwa.url}
              </a>
            </div>
          )}
        </div>

        {/* Content */}
        <div className="bg-white rounded-xl shadow-sm p-6">
          <div className="flex items-center gap-2 mb-4">
            <FileText className="w-5 h-5 text-gray-400" />
            <h2 className="text-lg font-semibold text-gray-800">المحتوى الكامل</h2>
          </div>
          <div className="arabic-text whitespace-pre-wrap text-gray-700 leading-relaxed max-h-96 overflow-y-auto p-4 bg-gray-50 rounded-lg">
            {fatwa.content}
          </div>
        </div>

        {/* Chunks */}
        <div className="bg-white rounded-xl shadow-sm p-6">
          <div className="flex items-center gap-2 mb-4">
            <Database className="w-5 h-5 text-gray-400" />
            <h2 className="text-lg font-semibold text-gray-800">
              الأجزاء المفهرسة ({fatwa.chunks.length})
            </h2>
          </div>
          <div className="space-y-3">
            {fatwa.chunks.map((chunk) => (
              <div key={chunk.id} className="p-4 bg-gray-50 rounded-lg">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-medium text-gray-500">
                    الجزء {chunk.chunk_index + 1}
                  </span>
                  <span className="text-xs text-gray-400 font-mono">
                    {chunk.vector_id}
                  </span>
                </div>
                <p className="arabic-text text-sm text-gray-700 line-clamp-3">
                  {chunk.content}
                </p>
              </div>
            ))}
          </div>
        </div>
      </main>
    </div>
  )
}
