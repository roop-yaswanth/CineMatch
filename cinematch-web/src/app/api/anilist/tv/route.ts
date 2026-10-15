import { NextRequest, NextResponse } from "next/server";
import { parseTmdbId } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { getAnimeShow, type AnimeLookup } from "@/lib/anilist-server";
import type { AnimeShowResponse } from "@/lib/anilist-core";

/**
 * AniList details for one TMDB show, for the in-app show page
 * (lib/anilist-server.ts does the work, lib/anilist-core.ts decides).
 *
 * Public data, the same for every visitor and keyed by the TMDB id only, so
 * the CDN keeps it:
 * - a match for 12 h (stale up to 3 days while it refreshes); 5 minutes when
 *   some related titles couldn't be matched to TMDB in time;
 * - "not anime" or "no AniList match" for a day;
 * - an AniList or TMDB failure for 5 minutes, during which the page simply
 *   shows TMDB's data, as for any other show.
 * Every answer is 200 `{ anime }` except the abuse guard (429/451) and a bad
 * id (400); the page treats anything but data as "no anime data".
 */
const CACHE_CONTROL: Record<AnimeLookup["kind"], string> = {
  match: "public, s-maxage=43200, stale-while-revalidate=259200",
  partial: "public, s-maxage=300, stale-while-revalidate=600",
  none: "public, s-maxage=86400, stale-while-revalidate=604800",
  error: "public, s-maxage=300, stale-while-revalidate=600",
};

/** One lookup per show at a time on this instance. */
const inFlight = new Map<number, Promise<AnimeLookup>>();

export async function GET(req: NextRequest): Promise<NextResponse<AnimeShowResponse>> {
  const blocked = guardPublicApi(req, "anime");
  if (blocked) return NextResponse.json({ anime: null }, { status: blocked.status, headers: blocked.headers });
  const id = parseTmdbId(req.nextUrl.searchParams.get("id"));
  if (!id) return NextResponse.json({ anime: null }, { status: 400 });

  let lookup = inFlight.get(id);
  if (!lookup) {
    lookup = getAnimeShow(id).finally(() => inFlight.delete(id));
    inFlight.set(id, lookup);
  }
  const { anime, kind } = await lookup;
  return NextResponse.json({ anime }, { headers: { "Cache-Control": CACHE_CONTROL[kind] } });
}
