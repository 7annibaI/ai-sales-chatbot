'use client'

import { useState, useEffect } from 'react'
import { useRouter } from 'next/navigation'

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

interface Fatwa {
  id: string
  fatwa_id: string
  title: string
  category?: string
  source_name: string
  url?: string
  page_or_time?: string
  created_at: string
}

interface Failure {
  id: string
  session_id?: string
  message: string
  refusal_reason?: string
  confidence?: string
  created_at: string
}

export default function AdminDashboard() {
  const [activeTab, setActiveTab] = useState<'fatwas' | 'upload' | 'failures'>('fatwas')
  const [fatwas, setFatwas] = useState<Fatwa[]>([])
  const [failures, setFailures] = useState<Failure[]>([])
  const [loading, setLoading] = useState(false)
  const [uploadFile, setUploadFile] = useState<File | null>(null)
  const [uploadSourceName, setUploadSourceName] = useState('')
  const router = useRouter()

  const getToken = () => {
    if (typeof window === 'undefined') return null
    return localStorage.getItem('admin_token')
  }

  const fetchFatwas = async () => {
    setLoading(true)
    try {
      const response = await fetch(`${API_URL}/admin/fatwas`, {
        headers: {
          'Authorization': `Bearer ${getToken()}`,
        },
      })
      if (response.ok) {
        const data = await response.json()
        setFatwas(data.fatwas)
      }
    } catch (error) {
      console.error('Failed to fetch fatwas', error)
    } finally {
      setLoading(false)
    }
  }

  const fetchFailures = async () => {
    setLoading(true)
    try {
      const response = await fetch(`${API_URL}/admin/failures`, {
        headers: {
          'Authorization': `Bearer ${getToken()}`,
        },
      })
      if (response.ok) {
        const data = await response.json()
        setFailures(data.failures)
      }
    } catch (error) {
      console.error('Failed to fetch failures', error)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (activeTab === 'fatwas') {
      fetchFatwas()
    } else if (activeTab === 'failures') {
      fetchFailures()
    }
  }, [activeTab])

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!uploadFile) return

    setLoading(true)
    const formData = new FormData()
    formData.append('file', uploadFile)
    if (uploadSourceName) {
      formData.append('source_name', uploadSourceName)
    }

    try {
      const response = await fetch(`${API_URL}/admin/upload`, {
        method: 'POST',
        headers: {
          'Authorization': `Bearer ${getToken()}`,
        },
        body: formData,
      })

      if (response.ok) {
        alert('تم رفع الملف بنجاح')
        setUploadFile(null)
        setUploadSourceName('')
        fetchFatwas()
      } else {
        alert('فشل رفع الملف')
      }
    } catch (error) {
      alert('حدث خطأ أثناء رفع الملف')
    } finally {
      setLoading(false)
    }
  }

  const handleLogout = () => {
    localStorage.removeItem('admin_token')
    router.push('/admin/login')
  }

  return (
    <div className="min-h-screen bg-gray-50">
      <div className="bg-white shadow">
        <div className="container mx-auto px-4 py-4 flex justify-between items-center">
          <h1 className="text-2xl font-bold">لوحة التحكم - Futwa AI</h1>
          <button
            onClick={handleLogout}
            className="px-4 py-2 bg-red-600 text-white rounded hover:bg-red-700"
          >
            تسجيل الخروج
          </button>
        </div>
      </div>

      <div className="container mx-auto px-4 py-8">
        <div className="flex gap-4 mb-6">
          <button
            onClick={() => setActiveTab('fatwas')}
            className={`px-4 py-2 rounded ${activeTab === 'fatwas' ? 'bg-green-600 text-white' : 'bg-gray-200'}`}
          >
            الفتاوى
          </button>
          <button
            onClick={() => setActiveTab('upload')}
            className={`px-4 py-2 rounded ${activeTab === 'upload' ? 'bg-green-600 text-white' : 'bg-gray-200'}`}
          >
            رفع ملف
          </button>
          <button
            onClick={() => setActiveTab('failures')}
            className={`px-4 py-2 rounded ${activeTab === 'failures' ? 'bg-green-600 text-white' : 'bg-gray-200'}`}
          >
            الأسئلة المرفوضة
          </button>
        </div>

        {activeTab === 'fatwas' && (
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-xl font-bold mb-4">قائمة الفتاوى</h2>
            {loading ? (
              <div>جاري التحميل...</div>
            ) : (
              <div className="overflow-x-auto">
                <table className="min-w-full">
                  <thead>
                    <tr className="border-b">
                      <th className="text-right py-2">العنوان</th>
                      <th className="text-right py-2">المصدر</th>
                      <th className="text-right py-2">الفئة</th>
                      <th className="text-right py-2">التاريخ</th>
                    </tr>
                  </thead>
                  <tbody>
                    {fatwas.map((fatwa) => (
                      <tr key={fatwa.id} className="border-b">
                        <td className="py-2">{fatwa.title}</td>
                        <td className="py-2">{fatwa.source_name}</td>
                        <td className="py-2">{fatwa.category || '-'}</td>
                        <td className="py-2">{new Date(fatwa.created_at).toLocaleDateString('ar')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {activeTab === 'upload' && (
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-xl font-bold mb-4">رفع ملف جديد</h2>
            <form onSubmit={handleUpload} className="space-y-4">
              <div>
                <label className="block text-sm font-medium mb-1">الملف (PDF, JSON, TXT)</label>
                <input
                  type="file"
                  accept=".pdf,.json,.txt,.md"
                  onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                  required
                  className="w-full px-3 py-2 border rounded"
                />
              </div>
              <div>
                <label className="block text-sm font-medium mb-1">اسم المصدر (اختياري)</label>
                <input
                  type="text"
                  value={uploadSourceName}
                  onChange={(e) => setUploadSourceName(e.target.value)}
                  className="w-full px-3 py-2 border rounded"
                />
              </div>
              <button
                type="submit"
                disabled={loading || !uploadFile}
                className="px-6 py-2 bg-green-600 text-white rounded hover:bg-green-700 disabled:opacity-50"
              >
                {loading ? 'جاري الرفع...' : 'رفع'}
              </button>
            </form>
          </div>
        )}

        {activeTab === 'failures' && (
          <div className="bg-white rounded-lg shadow p-6">
            <h2 className="text-xl font-bold mb-4">الأسئلة المرفوضة</h2>
            {loading ? (
              <div>جاري التحميل...</div>
            ) : (
              <div className="space-y-4">
                {failures.map((failure) => (
                  <div key={failure.id} className="border rounded p-4">
                    <div className="font-semibold">{failure.message}</div>
                    {failure.refusal_reason && (
                      <div className="text-sm text-gray-600 mt-1">
                        السبب: {failure.refusal_reason}
                      </div>
                    )}
                    <div className="text-xs text-gray-500 mt-2">
                      {new Date(failure.created_at).toLocaleString('ar')}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
