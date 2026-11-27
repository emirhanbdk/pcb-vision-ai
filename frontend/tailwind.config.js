/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        darkBg: '#050505',
        primaryBlue: '#1d4ed8',
        accentGreen: '#10b981',
      },
      fontFamily: {
        sans: ['Inter', 'Manrope', 'sans-serif'],
        serif: ['Instrument Serif', 'serif'],
      },
      boxShadow: {
        blueGlow: '0 0 20px rgba(29, 78, 216, 0.25)',
        greenGlow: '0 0 20px rgba(16, 185, 129, 0.25)',
        neonBlue: '0 0 30px rgba(29, 78, 216, 0.4)',
      }
    },
  },
  plugins: [],
}
