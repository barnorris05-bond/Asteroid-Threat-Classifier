import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        void: "#0b0f17",
        deep: "#0d1421",
        panel: "rgba(17, 23, 34, 0.72)",
        line: "rgba(226, 232, 240, 0.11)",
        "line-strong": "rgba(226, 232, 240, 0.2)",
        cyber: "#7dd3fc",
        orbital: "#7dd3fc",
        gate: "#34d399",
        sage: "#6ee7b7",
        watch: "#fbbf24",
        ochre: "#f59e0b",
        threat: "#f87171",
        coral: "#e05252",
        ink: "#edf0f5",
        muted: "#a3aec2",
        quiet: "#6e7b91",
      },
      fontFamily: {
        display: ["var(--font-display)", "Space Grotesk", "sans-serif"],
        serif: ["var(--font-serif)", "Instrument Serif", "Georgia", "serif"],
        mono: ["var(--font-mono)", "IBM Plex Mono", "Consolas", "monospace"],
        sans: ["var(--font-sans)", "Inter", "Segoe UI", "sans-serif"],
      },
      boxShadow: {
        hud: "0 18px 50px rgba(0, 0, 0, 0.35)",
        soft: "0 12px 36px rgba(0, 0, 0, 0.28)",
        glowCyan: "0 0 22px rgba(125, 211, 252, 0.2)",
        glowRed: "0 0 24px rgba(248, 113, 113, 0.2)",
      },
      borderRadius: {
        card: "12px",
        panel: "16px",
      },
    },
  },
  plugins: [],
};

export default config;
