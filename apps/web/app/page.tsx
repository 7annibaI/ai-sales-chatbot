'use client'

import { useState, useRef, useEffect } from 'react'
import ChatInterface from './components/ChatInterface'

export default function Home() {
  return (
    <main className="min-h-screen bg-gradient-to-br from-green-50 to-blue-50">
      <div className="container mx-auto px-4 py-8">
        <header className="text-center mb-8">
          <h1 className="text-4xl font-bold text-gray-800 mb-2">
            Futwa AI
          </h1>
          <p className="text-lg text-gray-600">
            مساعد البحث في فتاوى الشيخ أحمد الخليلي
          </p>
          <p className="text-sm text-gray-500 mt-2">
            تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.
          </p>
        </header>
        <ChatInterface />
      </div>
    </main>
  )
}
