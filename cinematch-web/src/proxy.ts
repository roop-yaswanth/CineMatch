import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";
import { buildCsp } from "@/lib/csp";
import { isBlockedCountry } from "@/lib/geo";

/**
 * Server-side route gate
 */
const PROTECTED = ["/dashboard", "/onboarding", "/your-likes", "/search", "/explore"];

/** Pages a visitor from a blocked country may still read (the legal pages and
 *  the "not available" page itself). */
const ALWAYS_READABLE = new Set(["/unavailable", "/privacy", "/terms", "/about"]);

export function proxy(req: NextRequest) {
  const { pathname } = req.nextUrl;

  // Per-request CSP nonce (src/lib/csp.ts). The CSP goes on the *request* as
  // well so Next.js stamps the nonce on its own bootstrap scripts, and
  // `x-nonce` lets layout.tsx stamp the inline scripts it owns. Reading it
  // there makes every page render per request — that is the price of
  // dropping 'unsafe-inline' from script-src.
  const nonce = btoa(crypto.randomUUID());
  const csp = buildCsp(nonce, process.env.NODE_ENV === "development");
  const requestHeaders = new Headers(req.headers);
  requestHeaders.set("x-nonce", nonce);
  requestHeaders.set("Content-Security-Policy", csp);
  const withCsp = (res: NextResponse) => {
    res.headers.set("Content-Security-Policy", csp);
    return res;
  };
  const pass = () => withCsp(NextResponse.next({ request: { headers: requestHeaders } }));

  // Not offered in CN/RU (see src/lib/geo.ts). 451 = Unavailable For Legal
  // Reasons; the legal pages stay reachable.
  if (!ALWAYS_READABLE.has(pathname) && isBlockedCountry(req.headers.get("x-vercel-ip-country"))) {
    const url = req.nextUrl.clone();
    url.pathname = "/unavailable";
    url.search = "";
    return withCsp(NextResponse.rewrite(url, { status: 451, request: { headers: requestHeaders } }));
  }
  const cmAuth = req.cookies.get("cm_auth")?.value;
  const signedIn = Boolean(cmAuth);

  if (PROTECTED.some((p) => pathname === p || pathname.startsWith(`${p}/`))) {
    if (!signedIn) {
      const url = req.nextUrl.clone();
      url.pathname = "/login";
      url.searchParams.set("next", pathname);
      return NextResponse.redirect(url);
    }
    return pass();
  }

  // Already signed in? Skip the login screen.
  if (pathname === "/login" && signedIn) {
    const url = req.nextUrl.clone();
    const next = req.nextUrl.searchParams.get("next");
    url.pathname = next && PROTECTED.some((p) => next.startsWith(p)) ? next : "/dashboard";
    url.search = "";
    return NextResponse.redirect(url);
  }

  // Root route: default to /login for visitors, /dashboard for signed-in users
  if (pathname === "/") {
    const url = req.nextUrl.clone();
    url.pathname = signedIn ? "/dashboard" : "/login";
    return NextResponse.redirect(url);
  }

  return pass();
}

export const config = {
  // Every page except framework assets, API routes (they check the country
  // themselves) and static files. The legal pages are included so they get a
  // CSP nonce like every other page; the region block exempts them above.
  matcher: [
    "/((?!_next/|api/|sw\\.js|manifest\\.json|robots\\.txt|sitemap\\.xml|.*\\.(?:png|jpg|jpeg|svg|ico|webp|avif|js|css|txt|xml|json|woff2?)$).*)",
  ],
};
