"use client";

import { useMemo, useState } from "react";

type ChatSource = {
  title: string;
  source_name: string;
  url?: string | null;
  page_or_time?: string | null;
  excerpt: string;
};

type ChatResponse = {
  answer_ar: string;
  sources: ChatSource[];
  confidence: "HIGH" | "MEDIUM" | "LOW";
  disclaimer: string;
  refusal_reason?: string | null;
};

function apiBaseUrl() {
  // Prefer same-origin proxy routes (works in dev + tests).
  return "";
}

export default function ChatPage() {
  const [message, setMessage] = useState("");
  const [sessionId] = useState(() =>
    typeof crypto !== "undefined" ? crypto.randomUUID() : "dev-session"
  );
  const [loading, setLoading] = useState(false);
  const [resp, setResp] = useState<ChatResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showExcerpts, setShowExcerpts] = useState(false);

  const hasSources = (resp?.sources?.length ?? 0) > 0;
  const confidenceLabel = useMemo(() => {
    if (!resp) return null;
    if (resp.confidence === "HIGH") return "عالية";
    if (resp.confidence === "MEDIUM") return "متوسطة";
    return "منخفضة";
  }, [resp]);

  async function onSend() {
    setError(null);
    setResp(null);
    const trimmed = message.trim();
    if (!trimmed) return;
    setLoading(true);
    try {
      const r = await fetch(`${apiBaseUrl()}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed, session_id: sessionId })
      });
      const data = (await r.json()) as ChatResponse;
      setResp(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "حدث خطأ غير متوقع");
    } finally {
      setLoading(false);
    }
  }

  async function sendFeedback(rating: "up" | "down") {
    if (!resp) return;
    const note = window.prompt("ملاحظة اختيارية (يمكن تركها فارغة):") ?? undefined;
    try {
      await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          message: message.trim(),
          rating,
          note: note?.trim() ? note.trim() : undefined
        })
      });
    } catch {
      // ignore feedback errors in MVP UI
    }
  }

  return (
    <main className="mx-auto max-w-3xl px-4 py-8">
      <header className="mb-6">
        <h1 className="text-2xl font-semibold">Futwa AI</h1>
        <p className="mt-1 text-sm text-zinc-600">
          مساعد بحث في فتاوى الشيخ أحمد الخليلي — مع إسناد للمصادر فقط
        </p>
      </header>

      <section className="rounded-xl border bg-white p-4 shadow-sm">
        <label className="block text-sm font-medium text-zinc-700">
          سؤالك
        </label>
        <textarea
          className="mt-2 w-full rounded-lg border px-3 py-2 text-base outline-none focus:ring-2 focus:ring-zinc-300"
          rows={4}
          value={message}
          onChange={(e) => setMessage(e.target.value)}
          placeholder="اكتب سؤالك هنا..."
        />
        <div className="mt-3 flex items-center gap-3">
          <button
            className="rounded-lg bg-zinc-900 px-4 py-2 text-white disabled:opacity-50"
            onClick={onSend}
            disabled={loading}
          >
            {loading ? "جارٍ البحث..." : "إرسال"}
          </button>
          <span className="text-xs text-zinc-500">المعرف: {sessionId}</span>
        </div>
        {error ? (
          <p className="mt-3 text-sm text-red-600">{error}</p>
        ) : null}
      </section>

      {resp ? (
        <section className="mt-6 rounded-xl border bg-white p-4 shadow-sm">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">الإجابة</h2>
            <span className="text-xs text-zinc-500">
              الثقة: {confidenceLabel}
            </span>
          </div>
          <p className="mt-3 whitespace-pre-wrap leading-7">{resp.answer_ar}</p>
          <p className="mt-4 text-sm text-zinc-600">{resp.disclaimer}</p>

          <div className="mt-4 flex items-center justify-between gap-3">
            <details className="w-full">
              <summary className="cursor-pointer text-sm font-medium">
                عرض المصادر ({resp.sources.length})
              </summary>
              <div className="mt-3 space-y-3">
                {resp.sources.map((s, idx) => (
                  <div key={idx} className="rounded-lg border p-3">
                    <div className="text-sm font-semibold">{s.title}</div>
                    <div className="mt-1 text-xs text-zinc-600">
                      {s.source_name}
                      {s.page_or_time ? ` — ${s.page_or_time}` : ""}
                      {s.url ? (
                        <>
                          {" "}
                          —{" "}
                          <a
                            href={s.url}
                            target="_blank"
                            rel="noreferrer"
                            className="underline"
                          >
                            رابط
                          </a>
                        </>
                      ) : null}
                    </div>
                    {showExcerpts ? (
                      <p className="mt-2 whitespace-pre-wrap text-sm text-zinc-800">
                        {s.excerpt}
                      </p>
                    ) : null}
                  </div>
                ))}
                {!hasSources ? (
                  <p className="text-sm text-zinc-600">
                    لا توجد مصادر مسترجعة.
                  </p>
                ) : null}
              </div>
            </details>

            <label className="flex select-none items-center gap-2 text-sm text-zinc-700">
              <input
                type="checkbox"
                checked={showExcerpts}
                onChange={(e) => setShowExcerpts(e.target.checked)}
              />
              إظهار المقاطع المسترجعة
            </label>
          </div>

          <div className="mt-4 flex items-center justify-end gap-2">
            <button
              className="rounded-lg border bg-white px-3 py-2 text-sm"
              onClick={() => sendFeedback("up")}
            >
              👍
            </button>
            <button
              className="rounded-lg border bg-white px-3 py-2 text-sm"
              onClick={() => sendFeedback("down")}
            >
              👎
            </button>
          </div>
        </section>
      ) : null}
    </main>
  );
}

