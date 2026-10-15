import { NextRequest, NextResponse } from "next/server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { getTvmazeNext } from "@/lib/tvmaze-server";
import type { TvmazeNextResponse } from "@/lib/tvmaze-core";

/**
 * The next episode's exact air time for one show (TVmaze), by the IMDb
 * and/or TheTVDB id TMDB lists for it. Public data: the CDN keeps an answer
 * for 30 minutes (schedules move), a TVmaze failure for 2 minutes. Always
 * 200 `{ next }` except the abuse guard and bad ids.
 */
export async function GET(req: NextRequest): Promise<NextResponse<TvmazeNextResponse>> {
  const blocked = guardPublicApi(req);
  if (blocked) return NextResponse.json({ next: null }, { status: blocked.status, headers: blocked.headers });
  const imdbRaw = req.nextUrl.searchParams.get("imdb");
  const tvdbRaw = req.nextUrl.searchParams.get("tvdb");
  const imdb = imdbRaw && /^tt\d{5,10}$/.test(imdbRaw) ? imdbRaw : null;
  const tvdb = tvdbRaw && /^[1-9]\d{0,9}$/.test(tvdbRaw) ? Number(tvdbRaw) : null;
  if (!imdb && !tvdb) return NextResponse.json({ next: null }, { status: 400 });

  const { next, ok } = await getTvmazeNext({ imdb, tvdb });
  return NextResponse.json(
    { next },
    { headers: { "Cache-Control": ok ? "public, s-maxage=1800, stale-while-revalidate=3600" : "public, s-maxage=120" } }
  );
}
