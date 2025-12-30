import "./globals.css";

import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Futwa AI",
  description: "مساعد بحث في فتاوى الشيخ أحمد الخليلي"
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="ar" dir="rtl">
      <body className="min-h-screen bg-zinc-50 text-zinc-900">
        {children}
      </body>
    </html>
  );
}

