'use client';

import { useState, useEffect } from 'react';
import { Upload, FileText, CheckCircle, AlertCircle } from 'lucide-react';

interface Fatwa {
  id: number;
  title: string;
  source_name: string;
  created_at: string;
}

export default function AdminDashboard() {
  const [fatwas, setFatwas] = useState<Fatwa[]>([]);
  const [uploadStatus, setUploadStatus] = useState('');

  const fetchFatwas = async () => {
    const token = localStorage.getItem('admin_token');
    if (!token) return;

    try {
      const res = await fetch(`${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/admin/fatwas`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      if (res.ok) {
        setFatwas(await res.json());
      }
    } catch (e) {
      console.error(e);
    }
  };

  useEffect(() => {
    fetchFatwas();
  }, []);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    const token = localStorage.getItem('admin_token');
    setUploadStatus('جاري الرفع...');

    try {
      const res = await fetch(`${process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'}/admin/upload`, {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${token}` },
        body: formData,
      });

      if (res.ok) {
        setUploadStatus('تم الرفع بنجاح');
        fetchFatwas(); // Refresh list
      } else {
        setUploadStatus('فشل الرفع');
      }
    } catch (error) {
      setUploadStatus('خطأ في الاتصال');
    }
  };

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Upload Card */}
        <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
          <h2 className="text-lg font-bold mb-4 flex items-center gap-2">
            <Upload className="text-primary" size={20} />
            رفع مصادر جديدة
          </h2>
          <div className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center hover:bg-gray-50 transition cursor-pointer relative">
            <input 
              type="file" 
              className="absolute inset-0 opacity-0 cursor-pointer"
              onChange={handleUpload}
              accept=".json,.pdf,.txt" 
            />
            <p className="text-gray-500">اضغط لرفع ملف (JSON, PDF)</p>
          </div>
          {uploadStatus && (
            <div className="mt-4 text-sm font-medium text-center text-primary">
              {uploadStatus}
            </div>
          )}
        </div>

        {/* Stats Card (Placeholder) */}
        <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
          <h2 className="text-lg font-bold mb-4 flex items-center gap-2">
            <CheckCircle className="text-green-600" size={20} />
            حالة النظام
          </h2>
          <div className="space-y-2 text-sm text-gray-600">
             <p>عدد الفتاوى: {fatwas.length}</p>
             <p>حالة الفهرسة: <span className="text-green-600">نشط</span></p>
          </div>
        </div>
      </div>

      {/* Fatwas List */}
      <div className="bg-white rounded-xl shadow-sm border border-gray-100 overflow-hidden">
        <div className="p-6 border-b border-gray-100">
          <h2 className="text-lg font-bold flex items-center gap-2">
            <FileText className="text-primary" size={20} />
            سجل الفتاوى
          </h2>
        </div>
        <table className="w-full text-right text-sm">
          <thead className="bg-gray-50 text-gray-500">
            <tr>
              <th className="p-4 font-medium">العنوان</th>
              <th className="p-4 font-medium">المصدر</th>
              <th className="p-4 font-medium">تاريخ الإضافة</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-gray-100">
            {fatwas.map(fatwa => (
              <tr key={fatwa.id} className="hover:bg-gray-50">
                <td className="p-4 font-medium text-gray-900">{fatwa.title}</td>
                <td className="p-4 text-gray-600">{fatwa.source_name}</td>
                <td className="p-4 text-gray-400">{new Date(fatwa.created_at).toLocaleDateString('ar-EG')}</td>
              </tr>
            ))}
            {fatwas.length === 0 && (
              <tr>
                <td colSpan={3} className="p-8 text-center text-gray-400">لا توجد بيانات</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
