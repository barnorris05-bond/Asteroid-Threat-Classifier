import type { Metadata, Viewport } from "next";
import { IBM_Plex_Mono, Instrument_Serif, Inter, Space_Grotesk } from "next/font/google";
import "./globals.css";

const display = Space_Grotesk({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-display",
  display: "swap",
});

const serif = Instrument_Serif({
  subsets: ["latin"],
  weight: "400",
  style: ["normal", "italic"],
  variable: "--font-serif",
  display: "swap",
});

const plexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-mono",
  display: "swap",
});

const inter = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-sans",
  display: "swap",
});

const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL?.trim() || "https://asteroid-threat-classifier.vercel.app";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: "CNEOS · Planetary Defense Observatory",
    template: "%s · CNEOS Observatory",
  },
  description:
    "A recall-first Potentially Hazardous Asteroid classifier trained on 83,620 real NASA/JPL close approaches, with JPL orbital elements, XGBoost, isotonic calibration and TreeSHAP, served by FastAPI.",
  applicationName: "Asteroid Threat Classifier",
  openGraph: {
    title: "CNEOS · Planetary Defense Observatory",
    description:
      "Recall-first Potentially Hazardous Asteroid classifier (99.20% hold-out recall, PR-AUC 0.9958, ECE 0.0015) built on 83,620 NASA/JPL close approaches and TreeSHAP explainability.",
    type: "website",
    siteName: "CNEOS Planetary Defense Observatory",
    locale: "en_US",
  },
  twitter: {
    card: "summary_large_image",
    title: "CNEOS · Planetary Defense Observatory",
    description:
      "Recall-first Potentially Hazardous Asteroid classifier with JPL orbital elements, isotonic calibration and TreeSHAP explainability.",
  },
};

export const viewport: Viewport = {
  themeColor: "#0b0f17",
  width: "device-width",
  initialScale: 1,
  colorScheme: "dark",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html
      lang="en"
      className={`${display.variable} ${serif.variable} ${plexMono.variable} ${inter.variable}`}
    >
      <body className="bg-void font-sans text-ink antialiased">{children}</body>
    </html>
  );
}
