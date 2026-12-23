/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        adriti: {
          navy: "#1B365D",
          navyDark: "#0F2342",
          navyLight: "#2B4C7E",
          amber: "#D97706",
          amberLight: "#F59E0B",
          cyan: "#0284C7",
          ocean: "#0B1120",
          oceanPanel: "#111827",
          oceanCard: "#1E293B",
        },
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Cascadia Mono", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
