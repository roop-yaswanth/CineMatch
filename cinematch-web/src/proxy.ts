import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";
import { isBlockedCountry } from "@/lib/geo";

/**
 * Server-side route gate
 */
const PROTECTED = ["/dashboard", "/onboarding", "/your-likes", "/search", "/explore"];

export function proxy(req: NextRequest) {
  const { pathname } = req.nextUrl;

  // Not offered in CN/RU (see src/lib/geo.ts). 451 = Unavailable For Legal
  // Reasons; the legal pages stay reachable (excluded in the matcher).
  if (isBlockedCountry(req.headers.get("x-vercel-ip-country"))) {
    const url = req.nextUrl.clone();
    url.pathname = "/unavailable";
    url.search = "";
    return NextResponse.rewrite(url, { status: 451 });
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
    return NextResponse.next();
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

  return NextResponse.next();
}

export const config = {
  // Every page except framework assets, API routes (they check the country
  // themselves), static files, and the pages a blocked visitor may still read.
  matcher: [
    "/((?!_next/|api/|unavailable|privacy|terms|about|sw\\.js|manifest\\.json|robots\\.txt|sitemap\\.xml|.*\\.(?:png|jpg|jpeg|svg|ico|webp|avif|js|css|txt|xml|json|woff2?)$).*)",
  ],
};
