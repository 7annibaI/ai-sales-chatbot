'use client';

import { useEffect, useState } from 'react';
import { useRouter, useParams } from 'next/navigation';
import AdminLayout from '@/components/AdminLayout';
import { apiClient } from '@/lib/api';
import Link from 'next/link';

interface Chunk {
  id: number;
  chunk_text: string;
  chunk_index: number;
  page_or_time: string | null;
  embedding_id: string | null;
}

interface FatwaDetail {
  id: number;
  title: string;
  category: string | null;
  source_name: string;
  url: string | null;
  original_text: string;
  metadata: string | null;
  created_at: string;
  chunks: Chunk[];
}

export default function FatwaDetail() {
  const router = useRouter();
  const params = useParams();
  const id = params.id as string;
  
  const [fatwa, setFatwa] = useState<FatwaDetail | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [showOriginal, setShowOriginal] = useState(false);

  useEffect(() => {
    const token = apiClient.getToken();
    if (!token) {
      router.push('/admin/login');
      return;
    }

    loadFatwa();
  }, [id]);

  const loadFatwa = async () => {
    try {
      const data = await apiClient.getFatwa(parseInt(id));
      setFatwa(data);
    } catch (error) {
      console.error('Error loading fatwa:', error);
    } finally {
      setIsLoading(false);
    }
  };

  if (isLoading) {
    return (
      <AdminLayout>
        <div className="text-center py-12">
          <p className="text-gray-600">جاري التحميل...</p>
        </div>
      </AdminLayout>
    );
  }

  if (!fatwa) {
    return (
      <AdminLayout>
        <div className="text-center py-12">
          <p className="text-red-600">الفتوى غير موجودة</p>
          <Link href="/admin/fatwas" className="text-emerald-600 hover:underline mt-4 inline-block">
            العودة إلى القائمة
          </Link>
        </div>
      </AdminLayout>
    );
  }

  return (
    <AdminLayout>
      <div className="mb-6">
        <Link href="/admin/fatwas" className="text-emerald-600 hover:underline text-sm">
          ← العودة إلى القائمة
        </Link>
      </div>

      <div className="bg-white rounded-lg shadow-md p-6 mb-6">
        <h1 className="text-3xl font-bold text-gray-900 mb-4">
          {fatwa.title}
        </h1>
        
        <div className="grid grid-cols-2 gap-4 mb-6">
          <div>
            <span className="text-sm text-gray-500">المصدر:</span>
            <p className="font-medium">{fatwa.source_name}</p>
          </div>
          <div>
            <span className="text-sm text-gray-500">الفئة:</span>
            <p className="font-medium">{fatwa.category || '-'}</p>
          </div>
          <div>
            <span className="text-sm text-gray-500">عدد القطع:</span>
            <p className="font-medium">{fatwa.chunks.length}</p>
          </div>
          <div>
            <span className="text-sm text-gray-500">التاريخ:</span>
            <p className="font-medium">
              {new Date(fatwa.created_at).toLocaleDateString('ar-EG')}
            </p>
          </div>
        </div>

        {fatwa.url && (
          <div className="mb-4">
            <a
              href={fatwa.url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-emerald-600 hover:underline text-sm"
            >
              رابط المصدر الأصلي ↗
            </a>
          </div>
        )}

        <button
          onClick={() => setShowOriginal(!showOriginal)}
          className="text-sm text-gray-700 hover:text-gray-900 font-medium"
        >
          {showOriginal ? '▼ إخفاء النص الأصلي' : '▶ عرض النص الأصلي'}
        </button>

        {showOriginal && (
          <div className="mt-4 p-4 bg-gray-50 rounded-lg border border-gray-200 max-h-96 overflow-y-auto">
            <pre className="whitespace-pre-wrap text-sm text-gray-700 font-arabic">
              {fatwa.original_text}
            </pre>
          </div>
        )}
      </div>

      <div className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-xl font-semibold text-gray-900 mb-4">
          القطع النصية ({fatwa.chunks.length})
        </h2>
        
        <div className="space-y-4">
          {fatwa.chunks.map((chunk) => (
            <div
              key={chunk.id}
              className="border border-gray-200 rounded-lg p-4 hover:border-emerald-300 transition-colors"
            >
              <div className="flex justify-between items-start mb-2">
                <span className="text-xs font-medium text-gray-500">
                  قطعة رقم {chunk.chunk_index + 1}
                </span>
                {chunk.page_or_time && (
                  <span className="text-xs text-gray-500">
                    {chunk.page_or_time}
                  </span>
                )}
              </div>
              <p className="text-sm text-gray-700 leading-relaxed">
                {chunk.chunk_text}
              </p>
              {chunk.embedding_id && (
                <div className="mt-2 text-xs text-gray-400">
                  ID: {chunk.embedding_id}
                </div>
              )}
            </div>
          ))}
        </div>
      </div>
    </AdminLayout>
  );
}
