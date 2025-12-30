import { NextResponse } from "next/server";

import { apiBaseUrl, requireAdminToken } from "../_proxy";

export async function POST() {
  let token: string;
  try {
    token = await requireAdminToken();
  } catch {
    return NextResponse.json({ detail: "Unauthorized" }, { status: 401 });
  }

  const r = await fetch(`${apiBaseUrl()}/admin/reindex`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` }
  });

  const text = await r.text();
  return new NextResponse(text, {
    status: r.status,
    headers: { "Content-Type": "application/json" }
  });
}

