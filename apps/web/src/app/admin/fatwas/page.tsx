'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import AdminLayout from '@/components/AdminLayout';
import { apiClient } from '@/lib/api';
import Link from 'next/link';

interface Fatwa {
  id: number;
  title: string;
  category: string | null;
  source_name: string;
  url: string | null;
  created_at: string;
  chunks_count: number;
}

export default function AdminFatwas() {
  const router = useRouter();
  const [fatwas, setFatwas] = useState<Fatwa[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    const token = apiClient.getToken();
    if (!token) {
      router.push('/admin/login');
      return;
    }

    loadFatwas();
  }, []);

  const loadFatwas = async () => {
    try {
      const data = await apiClient.listFatwas();
      setFatwas(data);
    } catch (error) {
      console.error('Error loading fatwas:', error);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <AdminLayout>
      <div className="mb-8 flex justify-between items-center">
        <div>
          <h1 className="text-3xl font-bold text-gray-900 mb-2">
            إدارة الفتاوى
          </h1>
          <p className="text-gray-600">
            عرض وإدارة جميع الفتاوى المخزنة
          </p>
        </div>
        <Link href="/admin/upload">
          <button className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-lg font-medium transition-colors">
            + إضافة فتوى جديدة
          </button>
        </Link>
      </div>

      {isLoading ? (
        <div className="text-center py-12">
          <p className="text-gray-600">جاري التحميل...</p>
        </div>
      ) : fatwas.length === 0 ? (
        <div className="bg-white rounded-lg shadow-md p-12 text-center">
          <svg
            className="w-16 h-16 mx-auto text-gray-300 mb-4"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"
            />
          </svg>
          <p className="text-lg text-gray-600 mb-4">
            لا توجد فتاوى محفوظة حتى الآن
          </p>
          <Link href="/admin/upload">
            <button className="bg-emerald-600 hover:bg-emerald-700 text-white px-6 py-3 rounded-lg font-medium transition-colors">
              رفع فتوى جديدة
            </button>
          </Link>
        </div>
      ) : (
        <div className="bg-white rounded-lg shadow-md overflow-hidden">
          <table className="w-full">
            <thead className="bg-gray-50 border-b border-gray-200">
              <tr>
                <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                  العنوان
                </th>
                <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                  الفئة
                </th>
                <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                  المصدر
                </th>
                <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                  القطع
                </th>
                <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                  التاريخ
                </th>
                <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 uppercase tracking-wider">
                  إجراءات
                </th>
              </tr>
            </thead>
            <tbody className="bg-white divide-y divide-gray-200">
              {fatwas.map((fatwa) => (
                <tr key={fatwa.id} className="hover:bg-gray-50">
                  <td className="px-6 py-4 text-sm font-medium text-gray-900">
                    {fatwa.title}
                  </td>
                  <td className="px-6 py-4 text-sm text-gray-500">
                    {fatwa.category || '-'}
                  </td>
                  <td className="px-6 py-4 text-sm text-gray-500">
                    {fatwa.source_name}
                  </td>
                  <td className="px-6 py-4 text-sm text-gray-500">
                    {fatwa.chunks_count}
                  </td>
                  <td className="px-6 py-4 text-sm text-gray-500">
                    {new Date(fatwa.created_at).toLocaleDateString('ar-EG')}
                  </td>
                  <td className="px-6 py-4 text-sm">
                    <Link
                      href={`/admin/fatwas/${fatwa.id}`}
                      className="text-emerald-600 hover:text-emerald-900 font-medium"
                    >
                      عرض التفاصيل
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </AdminLayout>
  );
}
