import { NextRequest, NextResponse } from "next/server";
import { parseTmdbId } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { getFilmExtras, type FilmExtrasLookup } from "@/lib/film-extras-server";
import type { FilmExtrasResponse } from "@/lib/film-extras-core";

/**
 * Extra facts for one movie sheet: critic/audience scores (MDBList),
 * awards, box office, series order and review-site links (Wikidata), and
 * an "About this film" blurb (Wikipedia). See lib/film-extras-server.ts.
 *
 * Public data keyed by the TMDB id only, so the CDN keeps it: a full answer
 * for 12 h (stale up to 3 days), nothing-found for a day, and an answer with
 * a failed source (MDBList out of budget, Wikidata busy) for 10 minutes.
 * Every answer is 200 `{ extras }` except the abuse guard and a bad id; the
 * sheet treats anything but data as "no extras" and looks as it always did.
 */
const CACHE_CONTROL: Record<FilmExtrasLookup["kind"], string> = {
  full: "public, s-maxage=43200, stale-while-revalidate=259200",
  partial: "public, s-maxage=600, stale-while-revalidate=3600",
  none: "public, s-maxage=86400, stale-while-revalidate=604800",
};

/** One lookup per film at a time on this instance. */
const inFlight = new Map<number, Promise<FilmExtrasLookup>>();

export async function GET(req: NextRequest): Promise<NextResponse<FilmExtrasResponse>> {
  const blocked = guardPublicApi(req, "film");
  if (blocked) return NextResponse.json({ extras: null }, { status: blocked.status, headers: blocked.headers });
  const id = parseTmdbId(req.nextUrl.searchParams.get("id"));
  if (!id) return NextResponse.json({ extras: null }, { status: 400 });

  let lookup = inFlight.get(id);
  if (!lookup) {
    lookup = getFilmExtras(id).finally(() => inFlight.delete(id));
    inFlight.set(id, lookup);
  }
  const { extras, kind } = await lookup;
  return NextResponse.json({ extras }, { headers: { "Cache-Control": CACHE_CONTROL[kind] } });
}
