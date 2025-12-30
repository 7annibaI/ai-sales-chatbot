"use client";

import { useState } from "react";

export default function AdminUploadPage() {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  async function onUpload() {
    if (!file) return;
    setLoading(true);
    setStatus(null);
    try {
      const fd = new FormData();
      fd.set("file", file, file.name);
      const r = await fetch("/api/admin/upload", { method: "POST", body: fd });
      const data = (await r.json()) as { job_id?: string; detail?: string };
      if (!r.ok) {
        setStatus(data.detail ?? "فشل الرفع");
        return;
      }
      setStatus(`تم بدء الإدخال. job_id=${data.job_id}`);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : "خطأ غير متوقع");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="mx-auto max-w-2xl px-4 py-10">
      <h1 className="text-2xl font-semibold">رفع مصدر جديد</h1>
      <p className="mt-2 text-sm text-zinc-600">
        يدعم PDF/JSON/TXT. سيتم إدخال المحتوى وتحديث الفهرس.
      </p>

      <div className="mt-6 rounded-xl border bg-white p-4 shadow-sm">
        <input
          type="file"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        <button
          className="mt-4 rounded-lg bg-zinc-900 px-4 py-2 text-white disabled:opacity-50"
          disabled={!file || loading}
          onClick={onUpload}
        >
          {loading ? "جارٍ الرفع..." : "رفع"}
        </button>
        {status ? <p className="mt-3 text-sm text-zinc-700">{status}</p> : null}
      </div>
    </main>
  );
}

