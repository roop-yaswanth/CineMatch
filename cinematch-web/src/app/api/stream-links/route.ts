import { NextRequest, NextResponse } from "next/server";
import { unstable_cache } from "next/cache";
import { parseTmdbId } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { parseStreamingOptions, type StreamLinksByCountry } from "@/lib/streamLinks";

/**
 * Direct per-service watch links for one title, from the Streaming
 * Availability API (api.movieofthenight.com/v4, key in STREAMING_AVAILABILITY_API_KEY).
 *
 * The free plan is 1,000 requests a month and the API has no batch lookup
 * (one id per request), so every answer is kept:
 * - Next's Data Cache stores each title's links for 30 days, shared by every
 *   region and kept across deployments: a title costs one request a month,
 *   however many people open it. Catalogues change slowly; 30 days keeps
 *   links fresh enough.
 * - The CDN also caches the response for a day, so most opens never reach the
 *   function at all.
 * - Only "Where to watch" asks for links (the panel mounts on that click).
 * Failures (no key, quota spent, outage) are never stored: they answer with no
 * links and a short CDN cache, and the panel keeps its TMDB links.
 */
export type StreamLinksResponse = { countries: StreamLinksByCountry };

const API_BASE = "https://api.movieofthenight.com/v4";
const API_KEY = (process.env.STREAMING_AVAILABILITY_API_KEY ?? "").trim();
const EMPTY: StreamLinksResponse = { countries: {} };
const STORE_SECONDS = 30 * 24 * 60 * 60;

const cacheFor = (seconds: number) => ({
  "Cache-Control": `public, s-maxage=${seconds}, stale-while-revalidate=${seconds * 7}`,
});

/** One upstream call, remembered for STORE_SECONDS. Throws on any failure:
 *  unstable_cache never stores a thrown result, so errors are retried. */
const linksFor = unstable_cache(
  async (kind: "movie" | "tv", tmdbId: number): Promise<StreamLinksByCountry> => {
    const res = await fetch(`${API_BASE}/shows/${kind}/${tmdbId}?series_granularity=show`, {
      headers: { "X-API-Key": API_KEY, accept: "application/json" },
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
    });
    // Not in the API's catalogue: a real (empty) answer, worth keeping.
    if (res.status === 404) return {};
    if (!res.ok) throw new Error(`Streaming Availability API ${res.status}`);
    const data = (await res.json()) as { streamingOptions?: unknown };
    return parseStreamingOptions(data?.streamingOptions);
  },
  ["stream-links-v1"],
  { revalidate: STORE_SECONDS, tags: ["stream-links"] }
);

export async function GET(req: NextRequest): Promise<NextResponse<StreamLinksResponse>> {
  const blocked = guardPublicApi(req);
  if (blocked) return NextResponse.json(EMPTY, { status: blocked.status, headers: blocked.headers });

  const tmdbId = parseTmdbId(req.nextUrl.searchParams.get("id"));
  if (!tmdbId) return NextResponse.json(EMPTY, { status: 400 });
  // TMDB ids are per type: a show and a movie can share a number.
  const kind = req.nextUrl.searchParams.get("kind") === "tv" ? "tv" : "movie";
  if (!API_KEY) return NextResponse.json(EMPTY, { headers: { "Cache-Control": "no-store" } });

  try {
    const countries = await linksFor(kind, tmdbId);
    return NextResponse.json({ countries }, { headers: cacheFor(86400) });
  } catch {
    // Quota spent (429) or upstream trouble: retry a few minutes later.
    return NextResponse.json(EMPTY, { headers: cacheFor(300) });
  }
}
