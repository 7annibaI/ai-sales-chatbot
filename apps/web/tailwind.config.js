/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    './pages/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        primary: '#0f766e', // Teal 700
        secondary: '#f59e0b', // Amber 500
      },
      fontFamily: {
        sans: ['var(--font-inter)'], // We'll add a font later
      },
    },
  },
  plugins: [],
}
