"use client";

import { useParams } from "next/navigation";
import { useEffect, useState } from "react";

type Chunk = {
  id: number;
  chunk_index: number;
  text: string;
  source_name: string;
  page_or_time?: string | null;
  chroma_id: string;
};

type FatwaDetail = {
  id: number;
  fatwa_uid: string;
  title: string;
  category: string;
  source_name: string;
  url?: string | null;
  page_or_time?: string | null;
  content_text: string;
  chunks: Chunk[];
};

export default function AdminFatwaDetailPage({
}: Record<string, never>) {
  const params = useParams<{ id: string }>();
  const [data, setData] = useState<FatwaDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const id = params?.id;
      if (!id) return;
      const r = await fetch(`/api/admin/fatwas/${id}`);
      if (!r.ok) {
        setError("تعذر تحميل التفاصيل");
        return;
      }
      const d = (await r.json()) as FatwaDetail;
      if (!cancelled) setData(d);
    })().catch((e) => setError(e instanceof Error ? e.message : "خطأ"));
    return () => {
      cancelled = true;
    };
  }, [params?.id]);

  if (error) {
    return (
      <main className="mx-auto max-w-4xl px-4 py-10">
        <p className="text-sm text-red-600">{error}</p>
      </main>
    );
  }

  if (!data) {
    return (
      <main className="mx-auto max-w-4xl px-4 py-10">
        <p className="text-sm text-zinc-600">جارٍ التحميل...</p>
      </main>
    );
  }

  return (
    <main className="mx-auto max-w-4xl px-4 py-10">
      <h1 className="text-2xl font-semibold">{data.title || data.fatwa_uid}</h1>
      <div className="mt-2 text-xs text-zinc-600">
        {data.category ? `${data.category} — ` : ""}
        {data.source_name}
        {data.page_or_time ? ` — ${data.page_or_time}` : ""}
        {data.url ? (
          <>
            {" "}
            —{" "}
            <a className="underline" href={data.url} target="_blank" rel="noreferrer">
              رابط
            </a>
          </>
        ) : null}
      </div>

      <details className="mt-6 rounded-xl border bg-white p-4 shadow-sm">
        <summary className="cursor-pointer text-sm font-medium">
          عرض النص الكامل
        </summary>
        <p className="mt-3 whitespace-pre-wrap text-sm leading-7">
          {data.content_text}
        </p>
      </details>

      <section className="mt-6">
        <h2 className="text-lg font-semibold">المقاطع (Chunks)</h2>
        <div className="mt-3 space-y-3">
          {data.chunks.map((c) => (
            <div key={c.id} className="rounded-xl border bg-white p-4 shadow-sm">
              <div className="text-xs text-zinc-600">
                #{c.chunk_index} — {c.source_name}
                {c.page_or_time ? ` — ${c.page_or_time}` : ""} — {c.chroma_id}
              </div>
              <p className="mt-2 whitespace-pre-wrap text-sm leading-7">{c.text}</p>
            </div>
          ))}
        </div>
      </section>
    </main>
  );
}

