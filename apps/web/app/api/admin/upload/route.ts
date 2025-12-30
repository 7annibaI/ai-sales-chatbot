import { NextResponse } from "next/server";

import { apiBaseUrl, requireAdminToken } from "../_proxy";

export async function POST(req: Request) {
  let token: string;
  try {
    token = await requireAdminToken();
  } catch {
    return NextResponse.json({ detail: "Unauthorized" }, { status: 401 });
  }

  const form = await req.formData();
  const file = form.get("file");
  if (!(file instanceof File)) {
    return NextResponse.json({ detail: "Missing file" }, { status: 400 });
  }

  const out = new FormData();
  out.set("file", file, file.name);

  const r = await fetch(`${apiBaseUrl()}/admin/upload`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: out
  });

  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": "application/json" }
  });
}

