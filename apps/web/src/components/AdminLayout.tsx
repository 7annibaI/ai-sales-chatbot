'use client';

import { useRouter } from 'next/navigation';
import Link from 'next/link';
import { apiClient } from '@/lib/api';

export default function AdminLayout({ children }: { children: React.ReactNode }) {
  const router = useRouter();

  const handleLogout = () => {
    apiClient.logout();
    router.push('/admin/login');
  };

  return (
    <div className="min-h-screen bg-gray-50" dir="rtl">
      {/* Header */}
      <header className="bg-white shadow-sm">
        <div className="container mx-auto px-4 py-4">
          <div className="flex justify-between items-center">
            <div>
              <h1 className="text-2xl font-bold text-emerald-800">
                فتوى AI - لوحة الإدارة
              </h1>
            </div>
            <div className="flex items-center space-x-4 space-x-reverse">
              <Link
                href="/"
                className="text-sm text-gray-600 hover:text-gray-900"
              >
                الصفحة الرئيسية
              </Link>
              <button
                onClick={handleLogout}
                className="text-sm text-red-600 hover:text-red-800"
              >
                تسجيل الخروج
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Navigation */}
      <nav className="bg-white border-b border-gray-200">
        <div className="container mx-auto px-4">
          <div className="flex space-x-8 space-x-reverse">
            <Link
              href="/admin/dashboard"
              className="px-3 py-4 text-sm font-medium text-gray-700 hover:text-emerald-600 border-b-2 border-transparent hover:border-emerald-600"
            >
              لوحة التحكم
            </Link>
            <Link
              href="/admin/upload"
              className="px-3 py-4 text-sm font-medium text-gray-700 hover:text-emerald-600 border-b-2 border-transparent hover:border-emerald-600"
            >
              رفع فتوى
            </Link>
            <Link
              href="/admin/fatwas"
              className="px-3 py-4 text-sm font-medium text-gray-700 hover:text-emerald-600 border-b-2 border-transparent hover:border-emerald-600"
            >
              الفتاوى
            </Link>
            <Link
              href="/admin/failures"
              className="px-3 py-4 text-sm font-medium text-gray-700 hover:text-emerald-600 border-b-2 border-transparent hover:border-emerald-600"
            >
              الأسئلة الفاشلة
            </Link>
          </div>
        </div>
      </nav>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-8">
        {children}
      </main>
    </div>
  );
}
