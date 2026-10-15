import { NextResponse } from "next/server";
import { isBlockedCountry } from "@/lib/geo";
import { clientIp, createRateLimiter } from "@/lib/rate-limit";

/**
 * Abuse guard for the public TMDB-backed routes (/api/tmdb*, trailers, watch
 * providers). These spend our TMDB bearer token and need no sign-in (the login
 * page shows artwork too), so without a cap anyone could loop on them and burn
 * the quota. Per-IP token buckets, per server instance — a first defence, not
 * a fleet-wide limit. API routes are outside the proxy.ts matcher, so the
 * CN/RU region block (src/lib/geo.ts) is applied here as well.
 *
 * "art" is the poster/backdrop lookup that every card fires as it scrolls into
 * view, so it gets the roomier bucket; everything else is one call per modal,
 * rail or page. "anime" (/api/anilist/tv, one call per anime opened) is the
 * tightest: AniList's whole budget is about 30 requests a minute, shared by
 * every visitor, so one IP must not be able to spend it. "film"
 * (/api/film/extras, one call per movie sheet) sits between: its MDBList
 * scores come out of a 1,000-a-day budget for the whole site.
 */
const limiters = {
  art: createRateLimiter(240, 6),
  data: createRateLimiter(80, 2.5),
  anime: createRateLimiter(20, 0.25),
  film: createRateLimiter(40, 0.5),
};

export function guardPublicApi(req: Request, bucket: keyof typeof limiters = "data"): NextResponse | null {
  if (isBlockedCountry(req.headers.get("x-vercel-ip-country"))) {
    return NextResponse.json({ error: "Not available in your region" }, { status: 451 });
  }
  const rl = limiters[bucket].check(clientIp(req));
  if (!rl.allowed) {
    return NextResponse.json(
      { error: "Too many requests" },
      { status: 429, headers: { "Retry-After": String(rl.retryAfterSeconds) } }
    );
  }
  return null;
}
