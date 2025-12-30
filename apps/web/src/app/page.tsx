'use client';

import { useState } from 'react';
import ChatInterface from '@/components/ChatInterface';
import Link from 'next/link';

export default function Home() {
  return (
    <div className="min-h-screen bg-gradient-to-br from-emerald-50 to-teal-100">
      {/* Header */}
      <header className="bg-white shadow-sm">
        <div className="container mx-auto px-4 py-4">
          <div className="flex justify-between items-center">
            <div>
              <h1 className="text-2xl font-bold text-emerald-800">
                فتوى AI
              </h1>
              <p className="text-sm text-gray-600">
                مساعد البحث في فتاوى الشيخ أحمد الخليلي
              </p>
            </div>
            <Link
              href="/admin/login"
              className="text-sm text-emerald-700 hover:text-emerald-900 underline"
            >
              دخول الإدارة
            </Link>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="container mx-auto px-4 py-8">
        <div className="max-w-4xl mx-auto">
          {/* Welcome Card */}
          <div className="bg-white rounded-lg shadow-md p-6 mb-6">
            <h2 className="text-xl font-semibold text-gray-800 mb-3">
              مرحباً بك في مساعد فتوى AI
            </h2>
            <p className="text-gray-600 mb-4 leading-relaxed">
              هذا المساعد الذكي متخصص في البحث في فتاوى الشيخ أحمد بن حمد الخليلي
              المفتي العام لسلطنة عُمان. يمكنك طرح أسئلتك الشرعية وسيقوم المساعد
              بالبحث في قاعدة الفتاوى المعتمدة وتقديم الإجابة مع المصادر.
            </p>
            <div className="bg-amber-50 border border-amber-200 rounded-lg p-4">
              <p className="text-sm text-amber-900">
                <strong>تنبيه مهم:</strong> هذا مساعد بحث في فتاوى الشيخ أحمد
                الخليلي، وليس جهة إفتاء رسمية. للاستفتاء الرسمي يرجى الرجوع إلى
                مكتب الإفتاء.
              </p>
            </div>
          </div>

          {/* Chat Interface */}
          <ChatInterface />
        </div>
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-12">
        <div className="container mx-auto px-4 py-6">
          <p className="text-center text-sm text-gray-600">
            © 2024 فتوى AI - جميع الحقوق محفوظة
          </p>
        </div>
      </footer>
    </div>
  );
}
