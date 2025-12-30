import Link from "next/link";

import LogoutButton from "@/components/admin/LogoutButton";
import ReindexButton from "@/components/admin/ReindexButton";

export default function AdminHome() {
  return (
    <main className="mx-auto max-w-3xl px-4 py-10">
      <div className="flex items-center justify-between gap-3">
        <h1 className="text-2xl font-semibold">لوحة الإدارة</h1>
        <LogoutButton />
      </div>

      <div className="mt-6 rounded-xl border bg-white p-4 shadow-sm">
        <div className="flex flex-wrap items-center gap-3">
          <Link className="rounded-lg border px-3 py-2 text-sm" href="/admin/upload">
            رفع مصادر
          </Link>
          <Link className="rounded-lg border px-3 py-2 text-sm" href="/admin/fatwas">
            عرض الفتاوى
          </Link>
          <Link className="rounded-lg border px-3 py-2 text-sm" href="/admin/failures">
            أسئلة لم يُعثر لها على مصادر
          </Link>
          <ReindexButton />
        </div>
      </div>
    </main>
  );
}

