"use client";

import { useEffect, useState } from "react";

type Failure = {
  id: number;
  session_id: string;
  message: string;
  refusal_reason: string;
  confidence: string;
  created_at: string;
};

export default function AdminFailuresPage() {
  const [items, setItems] = useState<Failure[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const r = await fetch("/api/admin/failures");
      if (!r.ok) {
        setError("تعذر تحميل القائمة");
        return;
      }
      const data = (await r.json()) as Failure[];
      if (!cancelled) setItems(data);
    })().catch((e) => setError(e instanceof Error ? e.message : "خطأ"));
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <main className="mx-auto max-w-4xl px-4 py-10">
      <h1 className="text-2xl font-semibold">أسئلة لم يُعثر لها على مصادر</h1>
      {error ? <p className="mt-4 text-sm text-red-600">{error}</p> : null}
      <div className="mt-6 space-y-3">
        {items.map((x) => (
          <div key={x.id} className="rounded-xl border bg-white p-4 shadow-sm">
            <div className="text-xs text-zinc-600">
              {x.created_at} — {x.refusal_reason} — {x.confidence} — {x.session_id}
            </div>
            <p className="mt-2 whitespace-pre-wrap text-sm leading-7">{x.message}</p>
          </div>
        ))}
        {items.length === 0 && !error ? (
          <p className="text-sm text-zinc-600">لا توجد عناصر بعد.</p>
        ) : null}
      </div>
    </main>
  );
}

