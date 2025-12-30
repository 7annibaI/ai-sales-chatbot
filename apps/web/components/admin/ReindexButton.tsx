"use client";

import { useState } from "react";

export default function ReindexButton() {
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState<string | null>(null);

  return (
    <div className="flex items-center gap-3">
      <button
        className="rounded-lg bg-zinc-900 px-3 py-2 text-sm text-white disabled:opacity-50"
        disabled={loading}
        onClick={async () => {
          setLoading(true);
          setStatus(null);
          try {
            const r = await fetch("/api/admin/reindex", { method: "POST" });
            const data = (await r.json()) as { status?: string };
            setStatus(data.status ?? "ok");
          } catch {
            setStatus("error");
          } finally {
            setLoading(false);
          }
        }}
      >
        {loading ? "جارٍ..." : "إعادة الفهرسة"}
      </button>
      {status ? <span className="text-xs text-zinc-600">{status}</span> : null}
    </div>
  );
}

