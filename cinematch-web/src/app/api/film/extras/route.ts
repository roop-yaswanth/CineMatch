import { NextRequest, NextResponse } from "next/server";
import { parseTmdbId } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { getFilmExtras, type FilmExtrasLookup } from "@/lib/film-extras-server";
import type { ExtrasPart, FilmExtrasResponse } from "@/lib/film-extras-core";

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
 *
 * `?part=scores` (MDBList: fast) and `?part=facts` (Wikidata + Wikipedia:
 * a cold query can take seconds) let the sheet show the scores without
 * waiting for the rest; no `part` gives both merged.
 */
const CACHE_CONTROL: Record<FilmExtrasLookup["kind"], string> = {
  full: "public, s-maxage=43200, stale-while-revalidate=259200",
  partial: "public, s-maxage=600, stale-while-revalidate=3600",
  none: "public, s-maxage=86400, stale-while-revalidate=604800",
};

/** One lookup per film at a time on this instance. */
const inFlight = new Map<string, Promise<FilmExtrasLookup>>();

export async function GET(req: NextRequest): Promise<NextResponse<FilmExtrasResponse>> {
  // Facts never touch MDBList's budget, so only the scores half uses the tight bucket.
  const blocked = guardPublicApi(req, req.nextUrl.searchParams.get("part") === "facts" ? "data" : "film");
  if (blocked) return NextResponse.json({ extras: null }, { status: blocked.status, headers: blocked.headers });
  const id = parseTmdbId(req.nextUrl.searchParams.get("id"));
  if (!id) return NextResponse.json({ extras: null }, { status: 400 });

  const partParam = req.nextUrl.searchParams.get("part");
  const part: ExtrasPart | "all" = partParam === "scores" || partParam === "facts" ? partParam : "all";
  const key = `${id}:${part}`;
  let lookup = inFlight.get(key);
  if (!lookup) {
    lookup = getFilmExtras(id, part).finally(() => inFlight.delete(key));
    inFlight.set(key, lookup);
  }
  const { extras, kind } = await lookup;
  return NextResponse.json({ extras }, { headers: { "Cache-Control": CACHE_CONTROL[kind] } });
}
