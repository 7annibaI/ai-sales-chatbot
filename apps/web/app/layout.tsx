import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'Futwa AI - مساعد البحث في فتاوى الشيخ أحمد الخليلي',
  description: 'مساعد بحث في فتاوى الشيخ أحمد الخليلي',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="ar" dir="rtl">
      <body>{children}</body>
    </html>
  )
}
