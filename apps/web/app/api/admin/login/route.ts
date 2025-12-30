import { cookies } from "next/headers";
import { NextResponse } from "next/server";

export async function POST(req: Request) {
  const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
  const body = await req.text();

  const r = await fetch(`${apiBase}/admin/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body
  });

  const text = await r.text();
  if (!r.ok) {
    return new NextResponse(text, {
      status: r.status,
      headers: { "Content-Type": "application/json" }
    });
  }

  const data = JSON.parse(text) as { token: string };
  const jar = await cookies();
  jar.set("admin_token", data.token, {
    httpOnly: true,
    sameSite: "lax",
    path: "/",
    secure: false
  });

  return NextResponse.json({ status: "ok" });
}

