'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'
import { 
  BookOpen, 
  Upload, 
  RefreshCw, 
  AlertTriangle, 
  BarChart3, 
  LogOut,
  FileText,
  Database,
  Loader2,
  CheckCircle,
  XCircle
} from 'lucide-react'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Stats {
  fatwas_count: number
  chunks_count: number
  vector_chunks: number
  unresolved_failures: number
  embedding_model: string
}

interface Fatwa {
  id: number
  title: string
  title_ar: string | null
  category: string
  source_name: string
  source_type: string
  created_at: string
  chunks_count: number
}

export default function AdminDashboard() {
  const [stats, setStats] = useState<Stats | null>(null)
  const [fatwas, setFatwas] = useState<Fatwa[]>([])
  const [isLoading, setIsLoading] = useState(true)
  const [uploadStatus, setUploadStatus] = useState<'idle' | 'uploading' | 'success' | 'error'>('idle')
  const [uploadMessage, setUploadMessage] = useState('')
  const [reindexStatus, setReindexStatus] = useState<'idle' | 'processing' | 'success' | 'error'>('idle')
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

  const loadData = async () => {
    setIsLoading(true)
    try {
      const [statsRes, fatwasRes] = await Promise.all([
        fetchWithAuth(`${API_URL}/admin/stats`),
        fetchWithAuth(`${API_URL}/admin/fatwas`)
      ])

      if (statsRes.ok) {
        setStats(await statsRes.json())
      }
      if (fatwasRes.ok) {
        setFatwas(await fatwasRes.json())
      }
    } catch (error) {
      console.error('Failed to load data:', error)
    } finally {
      setIsLoading(false)
    }
  }

  useEffect(() => {
    loadData()
  }, [])

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return

    setUploadStatus('uploading')
    setUploadMessage('')

    const formData = new FormData()
    formData.append('file', file)

    try {
      const response = await fetchWithAuth(`${API_URL}/admin/upload`, {
        method: 'POST',
        body: formData
      })

      const data = await response.json()

      if (response.ok) {
        setUploadStatus('success')
        setUploadMessage(data.message)
        loadData()
      } else {
        setUploadStatus('error')
        setUploadMessage(data.detail || 'فشل رفع الملف')
      }
    } catch (error) {
      setUploadStatus('error')
      setUploadMessage('حدث خطأ أثناء رفع الملف')
    }

    // Reset file input
    e.target.value = ''
  }

  const handleReindex = async () => {
    setReindexStatus('processing')

    try {
      const response = await fetchWithAuth(`${API_URL}/admin/reindex`, {
        method: 'POST'
      })

      if (response.ok) {
        setReindexStatus('success')
        loadData()
      } else {
        setReindexStatus('error')
      }
    } catch (error) {
      setReindexStatus('error')
    }

    setTimeout(() => setReindexStatus('idle'), 3000)
  }

  const handleLogout = () => {
    localStorage.removeItem('admin_token')
    router.push('/admin/login')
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

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-white shadow-sm border-b">
        <div className="max-w-7xl mx-auto px-4 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <BookOpen className="w-8 h-8 text-primary-600" />
            <div>
              <h1 className="text-xl font-bold text-gray-800">لوحة تحكم فتوى AI</h1>
              <p className="text-sm text-gray-500">إدارة الفتاوى والمصادر</p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            <a href="/" className="text-sm text-gray-500 hover:text-primary-600">
              الصفحة الرئيسية
            </a>
            <button
              onClick={handleLogout}
              className="flex items-center gap-2 text-sm text-red-600 hover:text-red-700"
            >
              <LogOut className="w-4 h-4" />
              تسجيل الخروج
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-8">
        {/* Stats Grid */}
        {stats && (
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-8">
            <div className="bg-white rounded-xl shadow-sm p-6">
              <div className="flex items-center gap-3">
                <div className="w-12 h-12 bg-primary-100 rounded-lg flex items-center justify-center">
                  <FileText className="w-6 h-6 text-primary-600" />
                </div>
                <div>
                  <p className="text-2xl font-bold text-gray-800">{stats.fatwas_count}</p>
                  <p className="text-sm text-gray-500">فتوى</p>
                </div>
              </div>
            </div>
            <div className="bg-white rounded-xl shadow-sm p-6">
              <div className="flex items-center gap-3">
                <div className="w-12 h-12 bg-green-100 rounded-lg flex items-center justify-center">
                  <Database className="w-6 h-6 text-green-600" />
                </div>
                <div>
                  <p className="text-2xl font-bold text-gray-800">{stats.vector_chunks}</p>
                  <p className="text-sm text-gray-500">جزء مفهرس</p>
                </div>
              </div>
            </div>
            <div className="bg-white rounded-xl shadow-sm p-6">
              <div className="flex items-center gap-3">
                <div className="w-12 h-12 bg-amber-100 rounded-lg flex items-center justify-center">
                  <AlertTriangle className="w-6 h-6 text-amber-600" />
                </div>
                <div>
                  <p className="text-2xl font-bold text-gray-800">{stats.unresolved_failures}</p>
                  <p className="text-sm text-gray-500">أسئلة بدون إجابة</p>
                </div>
              </div>
            </div>
            <div className="bg-white rounded-xl shadow-sm p-6">
              <div className="flex items-center gap-3">
                <div className="w-12 h-12 bg-purple-100 rounded-lg flex items-center justify-center">
                  <BarChart3 className="w-6 h-6 text-purple-600" />
                </div>
                <div>
                  <p className="text-sm font-medium text-gray-800 truncate" title={stats.embedding_model}>
                    {stats.embedding_model.split('/').pop()}
                  </p>
                  <p className="text-sm text-gray-500">نموذج التضمين</p>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Actions Row */}
        <div className="flex flex-wrap gap-4 mb-8">
          <div className="relative">
            <input
              type="file"
              id="file-upload"
              className="hidden"
              accept=".pdf,.json,.txt,.md"
              onChange={handleFileUpload}
            />
            <label
              htmlFor="file-upload"
              className="flex items-center gap-2 bg-primary-600 text-white px-4 py-2 rounded-lg cursor-pointer hover:bg-primary-700 transition-colors"
            >
              {uploadStatus === 'uploading' ? (
                <Loader2 className="w-5 h-5 animate-spin" />
              ) : (
                <Upload className="w-5 h-5" />
              )}
              رفع ملف جديد
            </label>
          </div>

          <button
            onClick={handleReindex}
            disabled={reindexStatus === 'processing'}
            className="flex items-center gap-2 bg-white border px-4 py-2 rounded-lg hover:bg-gray-50 disabled:opacity-50 transition-colors"
          >
            {reindexStatus === 'processing' ? (
              <Loader2 className="w-5 h-5 animate-spin" />
            ) : reindexStatus === 'success' ? (
              <CheckCircle className="w-5 h-5 text-green-600" />
            ) : reindexStatus === 'error' ? (
              <XCircle className="w-5 h-5 text-red-600" />
            ) : (
              <RefreshCw className="w-5 h-5" />
            )}
            إعادة الفهرسة
          </button>

          <a
            href="/admin/failures"
            className="flex items-center gap-2 bg-white border px-4 py-2 rounded-lg hover:bg-gray-50 transition-colors"
          >
            <AlertTriangle className="w-5 h-5 text-amber-600" />
            الأسئلة الفاشلة
          </a>
        </div>

        {/* Upload Status */}
        {uploadStatus !== 'idle' && (
          <div className={`mb-6 p-4 rounded-lg flex items-center gap-3 ${
            uploadStatus === 'success' ? 'bg-green-50 text-green-800' :
            uploadStatus === 'error' ? 'bg-red-50 text-red-800' :
            'bg-blue-50 text-blue-800'
          }`}>
            {uploadStatus === 'uploading' && <Loader2 className="w-5 h-5 animate-spin" />}
            {uploadStatus === 'success' && <CheckCircle className="w-5 h-5" />}
            {uploadStatus === 'error' && <XCircle className="w-5 h-5" />}
            <span>{uploadMessage || 'جاري رفع الملف...'}</span>
          </div>
        )}

        {/* Fatwas Table */}
        <div className="bg-white rounded-xl shadow-sm overflow-hidden">
          <div className="px-6 py-4 border-b">
            <h2 className="text-lg font-semibold text-gray-800">الفتاوى المخزنة</h2>
          </div>
          
          {fatwas.length === 0 ? (
            <div className="p-8 text-center text-gray-500">
              <FileText className="w-12 h-12 mx-auto mb-3 text-gray-300" />
              <p>لا توجد فتاوى مخزنة بعد</p>
              <p className="text-sm mt-1">قم برفع ملف لإضافة فتاوى جديدة</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead className="bg-gray-50">
                  <tr>
                    <th className="text-right px-6 py-3 text-sm font-medium text-gray-500">العنوان</th>
                    <th className="text-right px-6 py-3 text-sm font-medium text-gray-500">التصنيف</th>
                    <th className="text-right px-6 py-3 text-sm font-medium text-gray-500">المصدر</th>
                    <th className="text-right px-6 py-3 text-sm font-medium text-gray-500">الأجزاء</th>
                    <th className="text-right px-6 py-3 text-sm font-medium text-gray-500">التاريخ</th>
                  </tr>
                </thead>
                <tbody className="divide-y">
                  {fatwas.map((fatwa) => (
                    <tr key={fatwa.id} className="hover:bg-gray-50">
                      <td className="px-6 py-4">
                        <a 
                          href={`/admin/fatwas/${fatwa.id}`}
                          className="text-primary-600 hover:underline font-medium"
                        >
                          {fatwa.title_ar || fatwa.title}
                        </a>
                      </td>
                      <td className="px-6 py-4">
                        <span className="px-2 py-1 bg-gray-100 rounded-full text-xs">
                          {getCategoryLabel(fatwa.category)}
                        </span>
                      </td>
                      <td className="px-6 py-4 text-sm text-gray-500">{fatwa.source_name}</td>
                      <td className="px-6 py-4 text-sm text-gray-500">{fatwa.chunks_count}</td>
                      <td className="px-6 py-4 text-sm text-gray-500">
                        {new Date(fatwa.created_at).toLocaleDateString('ar-SA')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}
