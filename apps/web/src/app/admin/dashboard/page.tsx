'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { apiClient } from '@/lib/api';
import AdminLayout from '@/components/AdminLayout';
import Link from 'next/link';

export default function AdminDashboard() {
  const router = useRouter();
  const [stats, setStats] = useState({ fatwas: 0, failures: 0 });
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    const token = apiClient.getToken();
    if (!token) {
      router.push('/admin/login');
      return;
    }

    loadStats();
  }, []);

  const loadStats = async () => {
    try {
      const [fatwas, failures] = await Promise.all([
        apiClient.listFatwas(0, 1),
        apiClient.getFailedQuestions(0, 1),
      ]);
      
      setStats({
        fatwas: fatwas.length,
        failures: failures.length,
      });
    } catch (error) {
      console.error('Error loading stats:', error);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <AdminLayout>
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">
          لوحة التحكم
        </h1>
        <p className="text-gray-600">
          مرحباً بك في لوحة إدارة فتوى AI
        </p>
      </div>

      {/* Quick Actions */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
        <Link href="/admin/upload">
          <div className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow cursor-pointer">
            <div className="flex items-center">
              <div className="bg-emerald-100 rounded-lg p-3">
                <svg
                  className="w-6 h-6 text-emerald-600"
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
              </div>
              <div className="mr-4">
                <h3 className="text-lg font-semibold text-gray-900">
                  رفع فتوى
                </h3>
                <p className="text-sm text-gray-600">
                  إضافة فتاوى جديدة
                </p>
              </div>
            </div>
          </div>
        </Link>

        <Link href="/admin/fatwas">
          <div className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow cursor-pointer">
            <div className="flex items-center">
              <div className="bg-blue-100 rounded-lg p-3">
                <svg
                  className="w-6 h-6 text-blue-600"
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
              </div>
              <div className="mr-4">
                <h3 className="text-lg font-semibold text-gray-900">
                  إدارة الفتاوى
                </h3>
                <p className="text-sm text-gray-600">
                  عرض وإدارة
                </p>
              </div>
            </div>
          </div>
        </Link>

        <Link href="/admin/failures">
          <div className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow cursor-pointer">
            <div className="flex items-center">
              <div className="bg-amber-100 rounded-lg p-3">
                <svg
                  className="w-6 h-6 text-amber-600"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"
                  />
                </svg>
              </div>
              <div className="mr-4">
                <h3 className="text-lg font-semibold text-gray-900">
                  الأسئلة الفاشلة
                </h3>
                <p className="text-sm text-gray-600">
                  مراجعة
                </p>
              </div>
            </div>
          </div>
        </Link>

        <div
          onClick={async () => {
            if (confirm('هل تريد إعادة فهرسة جميع الفتاوى؟')) {
              try {
                await apiClient.reindexFatwas();
                alert('تمت إعادة الفهرسة بنجاح');
              } catch (error) {
                alert('حدث خطأ في إعادة الفهرسة');
              }
            }
          }}
          className="bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow cursor-pointer"
        >
          <div className="flex items-center">
            <div className="bg-purple-100 rounded-lg p-3">
              <svg
                className="w-6 h-6 text-purple-600"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
                />
              </svg>
            </div>
            <div className="mr-4">
              <h3 className="text-lg font-semibold text-gray-900">
                إعادة الفهرسة
              </h3>
              <p className="text-sm text-gray-600">
                تحديث قاعدة البيانات
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Recent Activity */}
      <div className="bg-white rounded-lg shadow-md p-6">
        <h2 className="text-xl font-semibold text-gray-900 mb-4">
          نظرة عامة
        </h2>
        
        {isLoading ? (
          <p className="text-gray-600">جاري التحميل...</p>
        ) : (
          <div className="space-y-4">
            <div className="flex justify-between items-center border-b border-gray-200 pb-3">
              <span className="text-gray-700">عدد الفتاوى المحفوظة:</span>
              <span className="font-bold text-emerald-600">{stats.fatwas}</span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-gray-700">الأسئلة التي تحتاج مراجعة:</span>
              <span className="font-bold text-amber-600">{stats.failures}</span>
            </div>
          </div>
        )}
      </div>
    </AdminLayout>
  );
}
