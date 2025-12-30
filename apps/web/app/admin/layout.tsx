'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import Link from 'next/link';

export default function AdminLayout({
  children,
}: {
  children: React.ReactNode
}) {
  const router = useRouter();
  const [authorized, setAuthorized] = useState(false);

  useEffect(() => {
    const token = localStorage.getItem('admin_token');
    if (!token) {
      router.push('/admin/login');
    } else {
      setAuthorized(true);
    }
  }, [router]);

  if (!authorized) return null;

  return (
    <div className="min-h-screen flex flex-col">
      <nav className="bg-gray-800 text-white p-4">
        <div className="max-w-6xl mx-auto flex justify-between items-center">
          <div className="font-bold text-xl">Futwa Admin</div>
          <div className="space-x-4 space-x-reverse">
             <Link href="/" className="hover:text-gray-300">الرئيسية</Link>
             <button onClick={() => {
               localStorage.removeItem('admin_token');
               router.push('/admin/login');
             }} className="hover:text-red-300">تسجيل خروج</button>
          </div>
        </div>
      </nav>
      <main className="flex-1 bg-gray-50 p-6">
        <div className="max-w-6xl mx-auto">
          {children}
        </div>
      </main>
    </div>
  );
}
