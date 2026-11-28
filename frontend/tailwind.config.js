/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  darkMode: ["class", '[data-theme="dark"]'],
  theme: {
    extend: {
      fontFamily: {
        sans: ["-apple-system", "BlinkMacSystemFont", "SF Pro Display", "SF Pro Text", "Helvetica Neue", "Arial", "sans-serif"],
        mono: ["SF Mono", "Menlo", "Monaco", "Consolas", "Liberation Mono", "Courier New", "monospace"],
      },
      colors: {
        ember: {
          DEFAULT: "#ff5c2b",
          soft:    "#ff8040",
          dim:     "rgba(255,92,43,0.15)",
          glow:    "rgba(255,92,43,0.35)",
        },
        smoke: {
          DEFAULT: "#67c5d4",
          dim:     "rgba(103,197,212,0.15)",
        },
        danger: {
          low:      "#34c759",
          moderate: "#ffd60a",
          high:     "#ff9f0a",
          veryhigh: "#ff5c2b",
          extreme:  "#c4402e",
        },
      },
      animation: {
        "slide-up":    "slideUp 0.35s cubic-bezier(0.25,0.46,0.45,0.94) both",
        "slide-down":  "slideDown 0.35s cubic-bezier(0.25,0.46,0.45,0.94) both",
        "fade-in":     "fadeIn 0.4s ease both",
        "scale-in":    "scaleIn 0.3s cubic-bezier(0.25,0.46,0.45,0.94) both",
        "pulse-soft":  "pulseSoft 2.2s ease-in-out infinite",
      },
      keyframes: {
        slideUp: {
          from: { transform: "translateY(20px)", opacity: "0" },
          to:   { transform: "translateY(0)",    opacity: "1" },
        },
        slideDown: {
          from: { transform: "translateY(-20px)", opacity: "0" },
          to:   { transform: "translateY(0)",    opacity: "1" },
        },
        fadeIn: {
          from: { opacity: "0" },
          to:   { opacity: "1" },
        },
        scaleIn: {
          from: { transform: "scale(0.95)", opacity: "0" },
          to:   { transform: "scale(1)",    opacity: "1" },
        },
        pulseSoft: {
          "0%, 100%": { opacity: "1" },
          "50%":      { opacity: "0.5" },
        },
      },
    },
  },
  plugins: [],
};
