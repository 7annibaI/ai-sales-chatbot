import { NextResponse } from "next/server";

export async function POST(req: Request) {
  const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
  const body = await req.text();

  const r = await fetch(`${apiBase}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body
  });

  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": "application/json" }
  });
}

