import type { NextConfig } from "next";

const _devOrigins = (process.env.NEXT_DEV_ORIGINS ?? "")
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean);

const nextConfig: NextConfig = {
  allowedDevOrigins: _devOrigins,

  images: {

    remotePatterns: [
      {
        protocol: "https",
        hostname: "image.tmdb.org",
        pathname: "/t/p/**",
      },
      // http.cat illustrations used by the global ErrorView (404/500/etc.)
      {
        protocol: "https",
        hostname: "http.cat",
        pathname: "/images/**",
      },
      // IMDb API poster art (m.media-amazon.com) shown for search results
      // that only exist on IMDb, not TMDB.
      {
        protocol: "https",
        hostname: "m.media-amazon.com",
        pathname: "/images/M/**",
      },
    ],
    // AVIF first, WebP fallback (Next auto-negotiates with the browser).
    formats: ["image/avif", "image/webp"],
    // Sizes tuned to our actual card widths (cards are 92, 130, 140 px;
    // hero posters up to ~360 / desktop modal poster up to ~500).
    imageSizes: [64, 92, 128, 160, 192, 256, 320, 384, 480],
    // For the few full-bleed images (modal hero, person profile bg).
    deviceSizes: [640, 750, 828, 1080, 1200, 1920, 2048, 3840],
    minimumCacheTTL: 60 * 60 * 24 * 30, // 30d — TMDB image URLs are immutable per id+size
  },

  // Enforce strict security headers across the entire app
  async headers() {
    // The Content Security Policy is NOT set here: it carries a per-request
    // nonce, so src/proxy.ts builds it (src/lib/csp.ts) for every page.
    return [
      {
        source: "/(.*)",
        headers: [
          // CSP (set in src/proxy.ts) supersedes X-Frame-Options via
          // frame-ancestors, but we keep both because some bots/proxies only
          // honor the older header.
          { key: "X-Frame-Options", value: "DENY" },
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
          {
            key: "Strict-Transport-Security",
            value: "max-age=31536000; includeSubDomains; preload",
          },
          {
            key: "Permissions-Policy",
            value: [
              "accelerometer=()",
              "ambient-light-sensor=()",
              "autoplay=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
              "battery=()",
              "browsing-topics=()",
              "camera=()",
              "compute-pressure=()",
              "display-capture=()",
              "document-domain=()",
              "encrypted-media=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
              "fullscreen=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
              "geolocation=()",
              "gyroscope=()",
              "magnetometer=()",
              "microphone=()",
              "midi=()",
              "payment=()",
              "picture-in-picture=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
              "publickey-credentials-get=()",
              "screen-wake-lock=()",
              "sync-xhr=()",
              "usb=()",
              "xr-spatial-tracking=()",
            ].join(", "),
          },
          { key: "X-DNS-Prefetch-Control", value: "on" },
          // unsafe-none required by Google Identity Services (GSI) so postMessage
          // calls between Google Sign-In popups/iframes and the page are not blocked by COOP.
          { key: "Cross-Origin-Opener-Policy", value: "unsafe-none" },
          { key: "Cross-Origin-Resource-Policy", value: "cross-origin" },
        ],
      },
    ];
  },
};

export default nextConfig;
