import { NextRequest, NextResponse } from "next/server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { getAwardShelf, type AwardShelfMovie } from "@/lib/film-extras-server";
import { isAwardShelfId } from "@/lib/film-extras-core";

/**
 * Explore's award shelves: every winner of one award (Wikidata), newest
 * first, with TMDB artwork. The list changes once a year, so the CDN keeps
 * it a day (stale up to a week); a Wikidata failure is a 502 cached for
 * 5 minutes.
 */
export async function GET(req: NextRequest): Promise<NextResponse<{ results: AwardShelfMovie[] } | { error: string }>> {
  const blocked = guardPublicApi(req);
  if (blocked) return blocked as NextResponse<{ error: string }>;
  const award = req.nextUrl.searchParams.get("award");
  if (!isAwardShelfId(award)) return NextResponse.json({ error: "Unknown award" }, { status: 400 });

  const results = await getAwardShelf(award);
  if (!results) {
    return NextResponse.json(
      { error: "Award list unavailable" },
      { status: 502, headers: { "Cache-Control": "public, s-maxage=300" } }
    );
  }
  return NextResponse.json(
    { results },
    { headers: { "Cache-Control": "public, s-maxage=86400, stale-while-revalidate=604800" } }
  );
}
