// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// CSP privacy: beta's csp.ts (whole file). frame-src names the private origin only for signed-in testers.
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// import { streamEmbedSources } from "@/lib/streamEmbed";
//
// /**
//  * Content Security Policy, built per request in src/proxy.ts so scripts can be
//  * authorised by a fresh nonce instead of 'unsafe-inline'. An injected inline
//  * <script> (XSS) has no nonce and is blocked; Next.js stamps the nonce on its
//  * own bootstrap/hydration scripts when it sees it in the CSP request header,
//  * and layout.tsx adds it to the two inline scripts it owns.
//  *
//  *   default-src 'self'         — only own origin by default.
//  *   script-src nonce + hosts   — 'unsafe-eval' is added in dev only: React dev
//  *                                mode uses eval() for callstack reconstruction;
//  *                                it is never present in production.
//  *   style-src 'unsafe-inline'  — required because we use inline style={} extensively.
//  *   img-src                    — TMDB posters, http.cat error illustrations, IMDb/Amazon poster art,
//  *                                AniList character photos, covers and service icons (s4.anilist.co).
//  *   frame-src youtube-nocookie — for trailer embeds; the stream embed's origin
//  *                                only for signed-in testers (see lib/streamEmbed).
//  *   connect-src                — fetch() targets: same-origin only (TMDB calls go through /api/*).
//  *   frame-ancestors 'none'     — modern equivalent of X-Frame-Options: DENY.
//  *   object-src 'none'          — no Flash / plugins.
//  *   base-uri 'self'            — block <base> tag injection.
//  *   form-action 'self'         — forms can only submit back to us.
//  *   upgrade-insecure-requests  — auto-rewrite any http: subresource to https:.
//  * https://accounts.google.com is allow-listed for Google Identity Services
//  * sign-in: the gsi/client script (script-src), the button stylesheet it
//  * injects (style-src), the button/One-Tap iframe (frame-src), and its
//  * token XHRs (connect-src).
//  */
// export function buildCsp(nonce: string, isDev: boolean, streamOrigin: string | null = null): string {
//   const scriptSrc = [
//     "script-src 'self'",
//     `'nonce-${nonce}'`,
//     isDev ? "'unsafe-eval'" : "",
//     "https://va.vercel-scripts.com https://accounts.google.com",
//   ]
//     .filter(Boolean)
//     .join(" ");
//
//   return [
//     "default-src 'self'",
//     scriptSrc,
//     "style-src 'self' 'unsafe-inline' https://accounts.google.com",
//     "img-src 'self' data: blob: https://image.tmdb.org https://www.themoviedb.org https://http.cat https://m.media-amazon.com https://s4.anilist.co",
//     "font-src 'self' data:",
//     `frame-src 'self' https://www.youtube-nocookie.com https://www.youtube.com https://accounts.google.com${streamOrigin ? ` ${streamEmbedSources(streamOrigin).join(" ")}` : ""}`,
//     "connect-src 'self' https://image.tmdb.org https://vitals.vercel-insights.com https://va.vercel-scripts.com https://accounts.google.com",
//     "worker-src 'self'",
//     "frame-ancestors 'none'",
//     "object-src 'none'",
//     "base-uri 'self'",
//     "form-action 'self'",
//     "upgrade-insecure-requests",
//   ].join("; ");
// }
