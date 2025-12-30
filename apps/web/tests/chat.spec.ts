import { test, expect } from '@playwright/test'

test.describe('Chat Interface', () => {
  test.beforeEach(async ({ page }) => {
    await page.goto('http://localhost:3000')
  })

  test('should display chat interface', async ({ page }) => {
    await expect(page.locator('h1')).toContainText('Futwa AI')
    await expect(page.locator('input[placeholder*="سؤالك"]')).toBeVisible()
  })

  test('should send a message', async ({ page }) => {
    const input = page.locator('input[placeholder*="سؤالك"]')
    await input.fill('ما حكم الصلاة؟')
    await page.locator('button:has-text("إرسال")').click()
    
    // Wait for response (might be loading or error)
    await page.waitForTimeout(2000)
    
    // Check that message appears (either user message or error)
    const messages = page.locator('[class*="bg-green-600"], [class*="bg-gray-100"]')
    await expect(messages.first()).toBeVisible()
  })
})
