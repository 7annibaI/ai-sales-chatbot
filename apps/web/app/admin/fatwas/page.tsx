"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

type FatwaItem = {
  id: number;
  fatwa_uid: string;
  title: string;
  category: string;
  source_name: string;
  page_or_time?: string | null;
};

export default function AdminFatwasPage() {
  const [items, setItems] = useState<FatwaItem[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const r = await fetch("/api/admin/fatwas");
      if (!r.ok) {
        setError("تعذر تحميل القائمة");
        return;
      }
      const data = (await r.json()) as FatwaItem[];
      if (!cancelled) setItems(data);
    })().catch((e) => setError(e instanceof Error ? e.message : "خطأ"));
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <main className="mx-auto max-w-4xl px-4 py-10">
      <h1 className="text-2xl font-semibold">الفتاوى</h1>
      {error ? <p className="mt-4 text-sm text-red-600">{error}</p> : null}
      <div className="mt-6 space-y-3">
        {items.map((f) => (
          <Link
            key={f.id}
            href={`/admin/fatwas/${f.id}`}
            className="block rounded-xl border bg-white p-4 shadow-sm hover:bg-zinc-50"
          >
            <div className="text-sm font-semibold">{f.title || f.fatwa_uid}</div>
            <div className="mt-1 text-xs text-zinc-600">
              {f.category ? `${f.category} — ` : ""}
              {f.source_name}
              {f.page_or_time ? ` — ${f.page_or_time}` : ""}
            </div>
          </Link>
        ))}
        {items.length === 0 && !error ? (
          <p className="text-sm text-zinc-600">لا توجد فتاوى بعد.</p>
        ) : null}
      </div>
    </main>
  );
}

