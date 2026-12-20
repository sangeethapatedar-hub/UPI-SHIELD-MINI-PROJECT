/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#0b1118",
        panel: "#111a24",
        line: "#243241",
        cyan: "#56c7dc",
      },
    },
  },
  plugins: [],
};
