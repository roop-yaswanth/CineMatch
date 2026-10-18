// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// Gate + CSP privacy: beta's proxy.ts (whole file). Passcode check before everything, per-request CSP and Permissions-Policy.
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// import { NextResponse } from "next/server";
// import type { NextRequest } from "next/server";
// import { buildCsp } from "@/lib/csp";
// import { buildPermissionsPolicy } from "@/lib/permissionsPolicy";
// import { streamEmbedOrigin } from "@/lib/streamEmbed";
// import { isBlockedCountry } from "@/lib/geo";
// import { GATE_COOKIE, hasGatePass } from "@/lib/siteGate";
// import { GATE_HEADER } from "@/lib/gateClient";
//
// /**
//  * Server-side route gate
//  */
// const PROTECTED = ["/dashboard", "/onboarding", "/your-likes", "/search", "/explore"];
//
// /**
//  * Reachable without the site passcode. Exact paths only — never prefixes or
//  * "anything ending in .png", which would let `/person/1.png` or
//  * `/api/x.json` slip past. Legal pages stay public (Google sign-in requires
//  * the privacy policy to be reachable); the cron route has its own secret.
//  */
// const PUBLIC_PATHS = new Set([
//   "/gate",
//   "/api/gate",
//   "/api/cron",
//   "/privacy",
//   "/terms",
//   "/unavailable",
//   "/robots.txt",
//   "/sitemap.xml",
//   "/manifest.json",
//   "/sw.js",
//   "/favicon.ico",
// ]);
// /** Top-level files from /public (icons, logo, placeholders): one path
//  *  segment, image/font types only. */
// const PUBLIC_ASSET = /^\/[A-Za-z0-9._-]+\.(?:png|jpe?g|svg|ico|webp|avif|woff2?)$/;
//
// /** Pages a visitor from a blocked country may still read (the legal pages and
//  *  the "not available" page itself). */
// const ALWAYS_READABLE = new Set(["/unavailable", "/privacy", "/terms", "/about"]);
//
// function noStore(res: NextResponse): NextResponse {
//   res.headers.set("Cache-Control", "no-store");
//   return res;
// }
//
// export async function proxy(req: NextRequest) {
//   const { pathname } = req.nextUrl;
//   const isApi = pathname === "/api" || pathname.startsWith("/api/");
//   const isPublic = PUBLIC_PATHS.has(pathname) || PUBLIC_ASSET.test(pathname);
//   const passed = await hasGatePass(req.cookies.get(GATE_COOKIE)?.value);
//
//   // The stream embed's origin goes into this page's policies only for a
//   // signed-in tester past the gate (passcode pass + sign-in cookie). The
//   // gate, the legal pages and signed-out visitors get policies that never
//   // name it (lib/streamEmbed).
//   const hasSignInCookie = req.cookies.has("cm_auth") || req.cookies.has("auth_token");
//   const streamOrigin = passed && hasSignInCookie ? streamEmbedOrigin() : null;
//
//   // Per-request CSP nonce (src/lib/csp.ts). The CSP goes on the *request* as
//   // well so Next.js stamps the nonce on its own bootstrap scripts, and
//   // `x-nonce` lets layout.tsx stamp the inline scripts it owns. Reading it
//   // there makes every page render per request — that is the price of
//   // dropping 'unsafe-inline' from script-src.
//   const nonce = btoa(crypto.randomUUID());
//   const csp = buildCsp(nonce, process.env.NODE_ENV === "development", streamOrigin);
//   const permissionsPolicy = buildPermissionsPolicy(streamOrigin);
//   const requestHeaders = new Headers(req.headers);
//   requestHeaders.set("x-nonce", nonce);
//   requestHeaders.set("Content-Security-Policy", csp);
//   const withCsp = (res: NextResponse) => {
//     res.headers.set("Content-Security-Policy", csp);
//     res.headers.set("Permissions-Policy", permissionsPolicy);
//     return res;
//   };
//   const pass = () => withCsp(NextResponse.next({ request: { headers: requestHeaders } }));
//
//   // Not offered in CN/RU (see src/lib/geo.ts). 451 = Unavailable For Legal
//   // Reasons. API routes answer 451 themselves; the legal pages stay readable.
//   if (
//     !isApi &&
//     !isPublic &&
//     !ALWAYS_READABLE.has(pathname) &&
//     isBlockedCountry(req.headers.get("x-vercel-ip-country"))
//   ) {
//     const url = req.nextUrl.clone();
//     url.pathname = "/unavailable";
//     url.search = "";
//     return withCsp(NextResponse.rewrite(url, { status: 451, request: { headers: requestHeaders } }));
//   }
//
//   // Site-wide passcode gate (src/lib/siteGate.ts): before Google sign-in,
//   // before everything. Pages go to /gate; API calls get a marked 401.
//   if (pathname === "/gate") {
//     // The passcode page itself: show it, or skip it once through.
//     if (!passed) return noStore(pass());
//     const url = req.nextUrl.clone();
//     url.pathname = "/";
//     url.search = "";
//     return noStore(NextResponse.redirect(url));
//   }
//   if (isPublic) return isApi ? NextResponse.next() : pass();
//   if (!passed) {
//     if (isApi) {
//       // Marked, so the client never mistakes it for an expired sign-in.
//       return NextResponse.json(
//         { error: "PASSCODE_REQUIRED" },
//         { status: 401, headers: { "Cache-Control": "no-store", [GATE_HEADER]: "required" } }
//       );
//     }
//     const url = req.nextUrl.clone();
//     url.pathname = "/gate";
//     url.search = "";
//     if (pathname !== "/") url.searchParams.set("next", `${pathname}${req.nextUrl.search}`);
//     return noStore(NextResponse.redirect(url));
//   }
//   if (isApi) return NextResponse.next();
//
//   const cmAuth = req.cookies.get("cm_auth")?.value;
//   const signedIn = Boolean(cmAuth);
//
//   if (PROTECTED.some((p) => pathname === p || pathname.startsWith(`${p}/`))) {
//     if (!signedIn) {
//       const url = req.nextUrl.clone();
//       url.pathname = "/login";
//       url.searchParams.set("next", pathname);
//       return NextResponse.redirect(url);
//     }
//     return pass();
//   }
//
//   // Already signed in? Skip the login screen.
//   if (pathname === "/login" && signedIn) {
//     const url = req.nextUrl.clone();
//     const next = req.nextUrl.searchParams.get("next");
//     url.pathname = next && PROTECTED.some((p) => next.startsWith(p)) ? next : "/dashboard";
//     url.search = "";
//     return NextResponse.redirect(url);
//   }
//
//   // Root route: default to /login for visitors, /dashboard for signed-in users
//   if (pathname === "/") {
//     const url = req.nextUrl.clone();
//     url.pathname = signedIn ? "/dashboard" : "/login";
//     return NextResponse.redirect(url);
//   }
//
//   return pass();
// }
//
// export const config = {
//   // Everything except Next.js's own build output (/_next: hashed JS/CSS
//   // chunks, the image optimizer, dev HMR — code, never user data). What is
//   // public beyond that is decided above, by exact path.
//   matcher: ["/((?!_next/).*)"],
// };
