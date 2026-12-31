import type { Metadata, Viewport } from "next";
import { Hind, IBM_Plex_Mono, Mukta } from "next/font/google";
import "./globals.css";
import "./shell.css";

// The Sakshya artifact's typefaces: Mukta (display) and Hind (body) both cover
// Devanagari; IBM Plex Mono for data.
const display = Mukta({
  subsets: ["latin", "devanagari"],
  weight: ["400", "600", "700", "800"],
  variable: "--font-display",
});
const body = Hind({
  subsets: ["latin", "devanagari"],
  weight: ["400", "500", "600"],
  variable: "--font-body",
});
const mono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400", "500"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "Sakshya · Ask your documents",
  description: "Ask questions about your English, Hindi and Marathi documents and see the page behind every answer.",
  robots: { index: false, follow: false }, // private documents: keep the app out of search engines
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#ffffff" },
    { media: "(prefers-color-scheme: dark)", color: "#131313" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${body.variable} ${mono.variable}`}>
      <body>{children}</body>
    </html>
  );
}
