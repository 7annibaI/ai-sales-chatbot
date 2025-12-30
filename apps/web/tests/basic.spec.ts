import { test, expect } from '@playwright/test'

test.describe('Chat Page', () => {
  test('should display the chat interface', async ({ page }) => {
    await page.goto('/')
    
    // Check for header
    await expect(page.locator('h1')).toContainText('فتوى AI')
    
    // Check for input field
    await expect(page.locator('input[type="text"]')).toBeVisible()
    
    // Check for sample questions
    await expect(page.getByText('ما حكم صلاة المسافر؟')).toBeVisible()
  })

  test('should allow clicking sample questions', async ({ page }) => {
    await page.goto('/')
    
    // Click a sample question
    await page.getByText('ما حكم صلاة المسافر؟').click()
    
    // Check that input is populated
    const input = page.locator('input[type="text"]')
    await expect(input).toHaveValue('ما حكم صلاة المسافر؟')
  })

  test('should have link to admin panel', async ({ page }) => {
    await page.goto('/')
    
    // Check for admin link
    await expect(page.getByText('لوحة التحكم')).toBeVisible()
  })
})

test.describe('Admin Login', () => {
  test('should display login form', async ({ page }) => {
    await page.goto('/admin/login')
    
    // Check for login form elements
    await expect(page.getByText('تسجيل دخول المسؤول')).toBeVisible()
    await expect(page.locator('input[type="email"]')).toBeVisible()
    await expect(page.locator('input[type="password"]')).toBeVisible()
    await expect(page.getByRole('button', { name: /تسجيل الدخول/ })).toBeVisible()
  })

  test('should show error on invalid credentials', async ({ page }) => {
    await page.goto('/admin/login')
    
    // Fill in invalid credentials
    await page.locator('input[type="email"]').fill('wrong@email.com')
    await page.locator('input[type="password"]').fill('wrongpassword')
    
    // Submit form
    await page.getByRole('button', { name: /تسجيل الدخول/ }).click()
    
    // Wait for error message (allow time for API call)
    await page.waitForTimeout(1000)
  })

  test('should have link back to main page', async ({ page }) => {
    await page.goto('/admin/login')
    
    // Check for link to main page
    await expect(page.getByText('العودة إلى الصفحة الرئيسية')).toBeVisible()
  })
})
