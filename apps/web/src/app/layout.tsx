import type { Metadata } from 'next';
import { Cairo } from 'next/font/google';
import './globals.css';

const cairo = Cairo({
  subsets: ['arabic', 'latin'],
  variable: '--font-cairo',
});

export const metadata: Metadata = {
  title: 'فتوى AI - مساعد البحث في فتاوى الشيخ أحمد الخليلي',
  description: 'مساعد ذكي للبحث في فتاوى الشيخ أحمد بن حمد الخليلي المفتي العام لسلطنة عمان',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="ar" dir="rtl">
      <body className={cairo.className}>{children}</body>
    </html>
  );
}
