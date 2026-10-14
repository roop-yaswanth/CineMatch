import { NextRequest, NextResponse } from "next/server";
import { parseTmdbId } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { parseStreamingOptions, type StreamLinksByCountry } from "@/lib/streamLinks";

/**
 * Direct per-service watch links for one title, from the Streaming
 * Availability API (api.movieofthenight.com/v4, key in STREAMING_AVAILABILITY_API_KEY).
 *
 * One upstream call per title covers every country, and the answer is cached
 * on Vercel's CDN for a day: the free plan is 1,000 requests a month, so a
 * title costs about one request per region per day, however many people open
 * it. Any failure (no key, quota spent, outage, unknown title) answers with no
 * links and a short cache, and the panel keeps its TMDB links.
 */
export type StreamLinksResponse = { countries: StreamLinksByCountry };

const API_BASE = "https://api.movieofthenight.com/v4";
const API_KEY = (process.env.STREAMING_AVAILABILITY_API_KEY ?? "").trim();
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
  if (!API_KEY) return NextResponse.json(EMPTY, { headers: { "Cache-Control": "no-store" } });

  try {
    const res = await fetch(`${API_BASE}/shows/${kind}/${tmdbId}?series_granularity=show`, {
      headers: { "X-API-Key": API_KEY, accept: "application/json" },
      // Cached by the CDN headers below instead: an error must not stick.
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
    });
    // Unknown to the API: won't change soon, so remember that for a day.
    if (res.status === 404) return NextResponse.json(EMPTY, { headers: cacheFor(86400) });
    // Quota spent (429) or upstream trouble: retry a few minutes later.
    if (!res.ok) return NextResponse.json(EMPTY, { headers: cacheFor(300) });
    const data = (await res.json()) as { streamingOptions?: unknown };
    return NextResponse.json(
      { countries: parseStreamingOptions(data?.streamingOptions) },
      { headers: cacheFor(86400) }
    );
  } catch {
    return NextResponse.json(EMPTY, { headers: cacheFor(300) });
  }
}
