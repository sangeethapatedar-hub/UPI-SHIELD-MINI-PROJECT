/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        void: "#050B14",
        abyss: "#0A1422",
        panel: "#0D1B2A",
        electric: "#21B8F3",
        cyanpulse: "#39D5E8",
        emerald: "#25D6A0",
        ink: "#F5F8FC",
        muted: "#9AAABD",
      },
      fontFamily: {
        display: ['"Michroma"', "sans-serif"],
        tech: ['"Chakra Petch"', "sans-serif"],
        mono: ['"Geist Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
        sans: ['"Inter"', "system-ui", "-apple-system", "sans-serif"],
      },
      boxShadow: {
        "glow-blue": "0 0 28px rgba(33, 184, 243, 0.22)",
        "glow-emerald": "0 0 28px rgba(37, 214, 160, 0.2)",
        "glass-panel": "0 18px 50px rgba(2, 6, 14, 0.65), inset 0 1px 0 rgba(245, 248, 252, 0.06)",
      },
    },
  },
  plugins: [],
};
