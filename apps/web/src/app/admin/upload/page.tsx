'use client';

import { useState } from 'react';
import AdminLayout from '@/components/AdminLayout';
import { apiClient } from '@/lib/api';

export default function AdminUpload() {
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState('');
  const [sourceName, setSourceName] = useState('');
  const [category, setCategory] = useState('');
  const [url, setUrl] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [message, setMessage] = useState<{ type: 'success' | 'error'; text: string } | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      // Auto-fill title from filename if empty
      if (!title) {
        const filename = e.target.files[0].name;
        setTitle(filename.replace(/\.[^/.]+$/, ''));
      }
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    
    if (!file) {
      setMessage({ type: 'error', text: 'يرجى اختيار ملف' });
      return;
    }

    setIsLoading(true);
    setMessage(null);

    try {
      const response = await apiClient.uploadFatwa(
        file,
        title,
        sourceName,
        category || undefined,
        url || undefined
      );
      
      setMessage({ type: 'success', text: response.message });
      
      // Reset form
      setFile(null);
      setTitle('');
      setSourceName('');
      setCategory('');
      setUrl('');
      
      // Reset file input
      const fileInput = document.getElementById('file-input') as HTMLInputElement;
      if (fileInput) fileInput.value = '';
    } catch (error: any) {
      setMessage({
        type: 'error',
        text: error.response?.data?.detail || 'حدث خطأ في رفع الملف'
      });
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <AdminLayout>
      <div className="max-w-2xl mx-auto">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">
          رفع فتوى جديدة
        </h1>
        <p className="text-gray-600 mb-8">
          قم برفع ملف فتوى بصيغة JSON، PDF، أو نص عادي
        </p>

        <div className="bg-white rounded-lg shadow-md p-6">
          <form onSubmit={handleSubmit} className="space-y-6">
            {/* File Upload */}
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-2">
                الملف *
              </label>
              <div className="border-2 border-dashed border-gray-300 rounded-lg p-6 text-center">
                <input
                  id="file-input"
                  type="file"
                  accept=".json,.pdf,.txt"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <label
                  htmlFor="file-input"
                  className="cursor-pointer"
                >
                  {file ? (
                    <div>
                      <p className="text-emerald-600 font-medium">{file.name}</p>
                      <p className="text-sm text-gray-500 mt-1">
                        ({(file.size / 1024).toFixed(2)} KB)
                      </p>
                    </div>
                  ) : (
                    <div>
                      <svg
                        className="w-12 h-12 mx-auto text-gray-400 mb-3"
                        fill="none"
                        stroke="currentColor"
                        viewBox="0 0 24 24"
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={2}
                          d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"
                        />
                      </svg>
                      <p className="text-gray-600">
                        انقر لاختيار ملف
                      </p>
                      <p className="text-xs text-gray-500 mt-1">
                        JSON, PDF, أو TXT
                      </p>
                    </div>
                  )}
                </label>
              </div>
            </div>

            {/* Title */}
            <div>
              <label htmlFor="title" className="block text-sm font-medium text-gray-700 mb-2">
                العنوان *
              </label>
              <input
                id="title"
                type="text"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                required
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-500 text-right"
                placeholder="مثال: حكم الصلاة في البيت"
              />
            </div>

            {/* Source Name */}
            <div>
              <label htmlFor="sourceName" className="block text-sm font-medium text-gray-700 mb-2">
                اسم المصدر *
              </label>
              <input
                id="sourceName"
                type="text"
                value={sourceName}
                onChange={(e) => setSourceName(e.target.value)}
                required
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-500 text-right"
                placeholder="مثال: فتاوى الشيخ أحمد الخليلي - الجزء الأول"
              />
            </div>

            {/* Category */}
            <div>
              <label htmlFor="category" className="block text-sm font-medium text-gray-700 mb-2">
                الفئة (اختياري)
              </label>
              <input
                id="category"
                type="text"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-500 text-right"
                placeholder="مثال: العبادات، المعاملات، الأحوال الشخصية"
              />
            </div>

            {/* URL */}
            <div>
              <label htmlFor="url" className="block text-sm font-medium text-gray-700 mb-2">
                الرابط (اختياري)
              </label>
              <input
                id="url"
                type="url"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-emerald-500 text-right"
                placeholder="https://example.com/fatwa"
              />
            </div>

            {/* Message */}
            {message && (
              <div
                className={`px-4 py-3 rounded-lg text-sm ${
                  message.type === 'success'
                    ? 'bg-green-50 border border-green-200 text-green-700'
                    : 'bg-red-50 border border-red-200 text-red-700'
                }`}
              >
                {message.text}
              </div>
            )}

            {/* Submit Button */}
            <button
              type="submit"
              disabled={isLoading || !file}
              className="w-full bg-emerald-600 hover:bg-emerald-700 disabled:bg-gray-400 text-white py-3 rounded-lg font-medium transition-colors"
            >
              {isLoading ? 'جاري الرفع...' : 'رفع الفتوى'}
            </button>
          </form>
        </div>

        {/* Info Box */}
        <div className="mt-6 bg-blue-50 border border-blue-200 rounded-lg p-4">
          <h3 className="font-semibold text-blue-900 mb-2">ملاحظات:</h3>
          <ul className="text-sm text-blue-800 space-y-1 list-disc list-inside">
            <li>ملفات JSON يجب أن تحتوي على حقول: title، source_name، text</li>
            <li>ملفات PDF والنص تتطلب إدخال العنوان واسم المصدر يدوياً</li>
            <li>سيتم تقسيم النص تلقائياً وإنشاء الفهرس الدلالي</li>
          </ul>
        </div>
      </div>
    </AdminLayout>
  );
}
