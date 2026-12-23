import type { Metadata } from "next";
import type { ReactNode } from "react";
import { Instrument_Sans, Literata } from "next/font/google";
import "./globals.css";

const ui = Instrument_Sans({ subsets: ["latin"], variable: "--font-ui" });
const reading = Literata({ subsets: ["latin"], variable: "--font-reading" });

export const metadata: Metadata = {
  title: "FilingLens",
  description: "Ask questions of Indian company filings and get answers that cite the exact page.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${ui.variable} ${reading.variable}`}>
      <body>{children}</body>
    </html>
  );
}
