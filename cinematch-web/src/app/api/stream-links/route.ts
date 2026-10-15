import { NextRequest, NextResponse } from "next/server";
import { backendHeaders, clientIpHeader } from "@/lib/backendHeaders";
import { parseTmdbId } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { sanitizeStreamLinks, type StreamLinksByCountry } from "@/lib/streamLinks";

/**
 * Direct per-service watch links for one title, for the Where-to-watch panel.
 *
 * The backend owns them (cinematchproapi/stream_links.py): Streaming
 * Availability API answers stored in MongoDB, refreshed every 30 days, the
 * last good copy kept if a refresh fails. This route only forwards and adds
 * a CDN layer on top, so most opens never reach the backend at all:
 * - settled answers (links found, or title not in the API's catalogue) are
 *   cached for a day;
 * - "unavailable" (backend asleep, key missing, quota spent with nothing
 *   stored) for 5 minutes, and the panel keeps its TMDB links meanwhile.
 * Only "Where to watch" asks for links (the panel mounts on that click).
 */
export type StreamLinksResponse = { countries: StreamLinksByCountry };

const HF_API_URL = process.env.HF_API_URL ?? "http://localhost:8000";
const EMPTY: StreamLinksResponse = { countries: {} };

const cacheFor = (seconds: number) => ({
  "Cache-Control": `public, s-maxage=${seconds}, stale-while-revalidate=${seconds * 7}`,
});

export async function GET(req: NextRequest): Promise<NextResponse<StreamLinksResponse>> {
  const blocked = guardPublicApi(req);
  if (blocked) return NextResponse.json(EMPTY, { status: blocked.status, headers: blocked.headers });

  const tmdbId = parseTmdbId(req.nextUrl.searchParams.get("id"));
  if (!tmdbId) return NextResponse.json(EMPTY, { status: 400 });
  // TMDB ids are per type: a show and a movie can share a number.
  const kind = req.nextUrl.searchParams.get("kind") === "tv" ? "tv" : "movie";

  try {
    const res = await fetch(`${HF_API_URL}/api/stream-links?tmdb_id=${tmdbId}&kind=${kind}`, {
      headers: backendHeaders({ accept: "application/json", ...clientIpHeader(req) }),
      cache: "no-store",
      signal: AbortSignal.timeout(10_000),
    });
    if (!res.ok) return NextResponse.json(EMPTY, { headers: cacheFor(300) });
    const data = (await res.json()) as { countries?: unknown; status?: string };
    const settled = data?.status === "ok" || data?.status === "not_found";
    return NextResponse.json(
      { countries: sanitizeStreamLinks(data?.countries) },
      { headers: cacheFor(settled ? 86400 : 300) }
    );
  } catch {
    // Backend asleep or unreachable: TMDB links meanwhile, retry soon.
    return NextResponse.json(EMPTY, { headers: cacheFor(300) });
  }
}
