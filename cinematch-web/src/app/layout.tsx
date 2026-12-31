import type { Metadata, Viewport } from "next";
import { Suspense } from "react";
import { headers } from "next/headers";
import { Inter, Instrument_Serif } from "next/font/google";
import { Analytics } from "@vercel/analytics/next";
import { SpeedInsights } from "@vercel/speed-insights/next";
import { SessionProvider } from "@/context/SessionContext";
import AppBottomNav from "@/components/AppBottomNav";
import ShowViewer from "@/components/tv/ShowViewer";
import AppFooter from "@/components/AppFooter";
import RouteTransition from "@/components/ui/RouteTransition";
import ToastHost from "@/components/ui/Toast";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

// Display face for headings only (rail titles, hero fallback titles, rank
// numerals): one voice with character against Inter's neutral body text.
// Self-hosted by next/font, so no new CSP origin. latin-ext covers
// transliterated film titles ("Bāhubali") in "Because you liked" headers.
const display = Instrument_Serif({
  subsets: ["latin", "latin-ext"],
  weight: "400",
  style: ["normal", "italic"],
  variable: "--font-instrument",
  display: "swap",
});

// metadataBase lets Next resolve relative OG/twitter image URLs against an
// absolute origin. Set it via env so dev / preview / prod each get the right
// host, and fall back to the public domain for production.
const SITE_URL = process.env.NEXT_PUBLIC_SITE_URL ?? "https://onlymovies.app";

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  // Page-level metadata can override `default`; the template appends the
  // brand so tabs and shares always identify the site.
  title: {
    default: "CineMatch",
    template: "%s · CineMatch",
  },
  description:
    "Cross-cultural movie recommendations that bridge cultures. Discover hidden gems from Korean, Japanese, Telugu, Spanish, and 20+ languages — curated by your taste profile.",
  applicationName: "CineMatch",
  keywords: [
    "movie recommendations",
    "cross-cultural cinema",
    "AI movie finder",
    "global cinema",
    "world cinema discovery",
    "CineMatch",
  ],
  authors: [{ name: "CineMatch" }],
  creator: "CineMatch",
  manifest: "/manifest.json?v=3",
  icons: {
    icon: [
      { url: "/favicon.ico?v=3", sizes: "any" },
      { url: "/icon-192.png?v=3", sizes: "192x192", type: "image/png" },
      { url: "/icon-512.png?v=3", sizes: "512x512", type: "image/png" },
    ],
    apple: [{ url: "/apple-touch-icon.png?v=3", sizes: "180x180", type: "image/png" }],
  },
  openGraph: {
    title: "CineMatch : Cross-cultural movie recommendations",
    description:
      "Find hidden gems from Korean, Japanese, Telugu, Spanish & more — curated by your taste.",
    type: "website",
    siteName: "CineMatch",
    url: SITE_URL,
    locale: "en_US",
  },
  twitter: {
    card: "summary_large_image",
    title: "CineMatch : Cross-cultural movie recommendations",
    description:
      "Find hidden gems from Korean, Japanese, Telugu, Spanish & more — curated by your taste.",
  },
  alternates: {
    canonical: SITE_URL,
  },
  robots: {
    index: false,
    googleBot: {
      index: false,
    },
  },
  other: {
    "mobile-web-app-capable": "yes",
    "apple-mobile-web-app-capable": "yes",
    "apple-mobile-web-app-status-bar-style": "black-translucent",
  },
};

// Next's typed viewport API instead of hand-rolled <meta> tags. viewport-fit
// lets the canvas extend under the iOS notch/home bar; themeColor tints
// Safari's chrome so top/bottom bars melt into the page background.
// maximumScale + userScalable disable pinch-to-zoom: this is an app-like PWA
// where zoom causes multi-touch gesture conflicts that redirect to home.
export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  maximumScale: 1,
  userScalable: false,
  viewportFit: "cover",
  themeColor: "#050507",
};

export default async function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  // CSP nonce minted per request in src/proxy.ts. The inline scripts below
  // carry it, so script-src can stay free of 'unsafe-inline'.
  const nonce = (await headers()).get("x-nonce") ?? undefined;
  return (
    <html lang="en" className={`${inter.variable} ${display.variable}`} suppressHydrationWarning>
      <body className={`${inter.className} ${inter.variable} bg-[var(--color-bg)] text-[var(--color-text-primary)] antialiased min-h-[100dvh] flex flex-col`}>
        {/* Top-inset setup, before any content paints.
            Android, installed app: viewport-fit=cover lets the page draw
            under the status bar / camera cutout, but several Android builds
            report env(safe-area-inset-top) as 0 there, so nothing reserved
            space. Fall back to viewport-fit=auto so the OS keeps the page
            below the status bar.
            iOS (Home Screen app or Safari tab): flag html[data-status-band]
            so the opaque .status-band below fills the status-bar area
            instead of iOS 26's blur of the content under it (see
            globals.css). Chrome/Edge/Firefox tabs on iOS keep their own
            toolbar there and are left alone. */}
        <script
          nonce={nonce}
          dangerouslySetInnerHTML={{
            __html: `
              (function () {
                try {
                  var ua = navigator.userAgent;
                  var installed = navigator.standalone === true ||
                    matchMedia('(display-mode: standalone), (display-mode: fullscreen)').matches;
                  if (/Android/i.test(ua)) {
                    if (!installed) return;
                    var m = document.querySelector('meta[name="viewport"]');
                    if (m) m.setAttribute('content', m.getAttribute('content').replace(/viewport-fit=cover/, 'viewport-fit=auto'));
                    return;
                  }
                  var iOS = /iPhone|iPad|iPod/.test(ua) ||
                    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
                  if (iOS && (installed || !/CriOS|EdgiOS|FxiOS|OPiOS/.test(ua))) {
                    document.documentElement.setAttribute('data-status-band', '');
                  }
                } catch (e) {}
              })();
            `,
          }}
        />
        <div className="status-band" aria-hidden="true" />
        {/* Artwork save guard: no right-click / Android long-press menu
            ("Save image", "Open image in new tab") and no drag-out on
            posters and backdrops. One delegated listener, so it covers
            images added later too. iOS long-press is handled in CSS
            (-webkit-touch-callout, globals.css). */}
        <script
          nonce={nonce}
          dangerouslySetInnerHTML={{
            __html: `
              (function () {
                function onArt(e) {
                  var t = e.target;
                  if (t instanceof Element && t.closest('img, picture, video')) e.preventDefault();
                }
                document.addEventListener('contextmenu', onArt);
                document.addEventListener('dragstart', onArt);
              })();
            `,
          }}
        />
        {/* Organization + WebApplication structured data so search engines
            can render rich cards and connect this domain to the brand. */}
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{
            __html: JSON.stringify({
              "@context": "https://schema.org",
              "@graph": [
                {
                  "@type": "Organization",
                  "@id": `${SITE_URL}/#org`,
                  name: "CineMatch",
                  url: SITE_URL,
                  logo: `${SITE_URL}/icon-512.png`,
                },
                {
                  "@type": "WebApplication",
                  "@id": `${SITE_URL}/#app`,
                  name: "CineMatch",
                  url: SITE_URL,
                  applicationCategory: "EntertainmentApplication",
                  operatingSystem: "Any",
                  description:
                    "Cross-cultural movie recommendations that bridge cultures. Find hidden gems from Korean, Japanese, Telugu, Spanish & 20+ languages.",
                  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
                  publisher: { "@id": `${SITE_URL}/#org` },
                },
              ],
            }),
          }}
        />
        <SessionProvider>
          <RouteTransition>{children}</RouteTransition>
          <AppFooter />
          {/* AppBottomNav uses useSearchParams; wrap it in Suspense so the
              rest of the layout still prerenders statically. */}
          <Suspense fallback={null}>
            <AppBottomNav />
          </Suspense>
          <ToastHost />
          <ShowViewer />
        </SessionProvider>
        <Analytics />
        <SpeedInsights />
        {/* PWA Service Worker — production only. sw.js serves /_next/static
            cache-first, which is right for hashed production assets but in
            `next dev` the chunk URLs never change, so a registered worker
            pins stale CSS/JS indefinitely. In development, remove any worker
            and its caches left over from earlier sessions. */}
        <script
          nonce={nonce}
          dangerouslySetInnerHTML={{
            __html:
              process.env.NODE_ENV === "production"
                ? `
              if ('serviceWorker' in navigator) {
                window.addEventListener('load', function() {
                  navigator.serviceWorker.register('/sw.js', { scope: '/' })
                    .catch(function(err) { console.warn('SW registration failed:', err); });
                });
              }
            `
                : `
              if ('serviceWorker' in navigator) {
                navigator.serviceWorker.getRegistrations().then(function(regs) {
                  if (!regs.length) return;
                  Promise.all(regs.map(function(r) { return r.unregister(); }))
                    .then(function() { return window.caches ? caches.keys() : []; })
                    .then(function(keys) { return Promise.all(keys.map(function(k) { return caches.delete(k); })); })
                    .then(function() { location.reload(); });
                });
              }
            `,
          }}
        />
      </body>
    </html>
  );
}

