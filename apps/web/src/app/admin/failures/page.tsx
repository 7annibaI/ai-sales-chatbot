'use client';

import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import AdminLayout from '@/components/AdminLayout';
import { apiClient } from '@/lib/api';

interface FailedQuestion {
  id: number;
  session_id: string;
  user_message: string;
  confidence: string;
  was_refused: boolean;
  refusal_reason: string | null;
  created_at: string;
}

export default function AdminFailures() {
  const router = useRouter();
  const [failures, setFailures] = useState<FailedQuestion[]>([]);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    const token = apiClient.getToken();
    if (!token) {
      router.push('/admin/login');
      return;
    }

    loadFailures();
  }, []);

  const loadFailures = async () => {
    try {
      const data = await apiClient.getFailedQuestions();
      setFailures(data);
    } catch (error) {
      console.error('Error loading failures:', error);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <AdminLayout>
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">
          الأسئلة الفاشلة
        </h1>
        <p className="text-gray-600">
          أسئلة المستخدمين التي لم يتم الإجابة عليها بنجاح (ثقة منخفضة أو رفض)
        </p>
      </div>

      {isLoading ? (
        <div className="text-center py-12">
          <p className="text-gray-600">جاري التحميل...</p>
        </div>
      ) : failures.length === 0 ? (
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
              d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"
            />
          </svg>
          <p className="text-lg text-gray-600">
            لا توجد أسئلة فاشلة
          </p>
          <p className="text-sm text-gray-500 mt-2">
            جميع الأسئلة تمت الإجابة عليها بنجاح
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {failures.map((failure) => (
            <div
              key={failure.id}
              className="bg-white rounded-lg shadow-md p-6"
            >
              <div className="flex justify-between items-start mb-3">
                <div className="flex-1">
                  <h3 className="font-semibold text-gray-900 mb-2">
                    {failure.user_message}
                  </h3>
                  
                  {failure.refusal_reason && (
                    <div className="bg-red-50 border border-red-200 rounded p-3 mb-3">
                      <p className="text-sm text-red-800">
                        <strong>سبب الرفض:</strong> {failure.refusal_reason}
                      </p>
                    </div>
                  )}
                </div>
                
                <div className="mr-4">
                  <span
                    className={`inline-block text-xs px-2 py-1 rounded ${
                      failure.confidence === 'HIGH'
                        ? 'bg-green-100 text-green-800'
                        : failure.confidence === 'MEDIUM'
                        ? 'bg-yellow-100 text-yellow-800'
                        : 'bg-red-100 text-red-800'
                    }`}
                  >
                    {failure.confidence}
                  </span>
                </div>
              </div>

              <div className="flex justify-between items-center text-sm text-gray-500">
                <span>
                  {new Date(failure.created_at).toLocaleString('ar-EG')}
                </span>
                <span className="text-xs">
                  Session: {failure.session_id.substring(0, 8)}...
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {failures.length > 0 && (
        <div className="mt-6 bg-blue-50 border border-blue-200 rounded-lg p-4">
          <h3 className="font-semibold text-blue-900 mb-2">نصائح:</h3>
          <ul className="text-sm text-blue-800 space-y-1 list-disc list-inside">
            <li>راجع هذه الأسئلة لتحسين قاعدة البيانات</li>
            <li>أضف فتاوى ذات صلة بالمواضيع المطلوبة</li>
            <li>تحقق من جودة الفهرسة إذا كانت الأسئلة ذات صلة بفتاوى موجودة</li>
          </ul>
        </div>
      )}
    </AdminLayout>
  );
}
