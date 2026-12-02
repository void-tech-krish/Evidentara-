/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#040814',
          900: '#081022',
          850: '#0c162d',
          800: '#111e38',
          700: '#1a2b4d',
        },
        medical: {
          50: '#eff6ff',
          100: '#dbeafe',
          500: '#3b82f6',
          600: '#2563eb',
          700: '#1d4ed8',
          800: '#1e40af',
          900: '#1e3a8a',
        },
        biomedical: {
          50: '#f0fdf4',
          100: '#dcfce7',
          500: '#10b981',
          600: '#059669',
          700: '#047857',
          800: '#065f46',
          900: '#064e3b',
        },
      },
      boxShadow: {
        'glass-dark': '0 8px 32px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(56, 189, 248, 0.1)',
        'glass-light': '0 4px 24px rgba(15, 23, 42, 0.05), 0 1px 3px rgba(15, 23, 42, 0.04)',
        'glow-cyan': '0 0 24px rgba(34, 211, 238, 0.18)',
        'glow-violet': '0 0 24px rgba(139, 92, 246, 0.18)',
      },
    },
  },
  plugins: [],
};
