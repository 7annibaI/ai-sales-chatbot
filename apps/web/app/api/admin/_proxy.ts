import { cookies } from "next/headers";

export function apiBaseUrl() {
  return process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
}

export async function requireAdminToken(): Promise<string> {
  const jar = await cookies();
  const token = jar.get("admin_token")?.value;
  if (!token) throw new Error("Missing admin token");
  return token;
}

