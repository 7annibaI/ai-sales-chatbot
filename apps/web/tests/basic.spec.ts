import { test, expect } from "@playwright/test";

test("home loads (RTL Arabic)", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("dir", "rtl");
  await expect(page.getByRole("heading", { name: "Futwa AI" })).toBeVisible();
});

test("admin requires login", async ({ page }) => {
  await page.goto("/admin");
  await expect(page).toHaveURL(/\/admin\/login$/);
  await expect(page.getByRole("heading", { name: "تسجيل دخول الإدارة" })).toBeVisible();
});

