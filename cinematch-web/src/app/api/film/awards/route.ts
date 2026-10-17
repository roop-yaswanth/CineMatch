import { NextRequest, NextResponse } from "next/server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import { getAwardIndex, getAwardRail, type AwardRailPage } from "@/lib/film-extras-server";
import type { AwardIndex } from "@/lib/film-extras-core";

/**
 * Award winners (Wikidata), two views:
 * - `?view=index`: TMDB id → award, for the pill on every poster in the app
 *   (ids only, a few KB, no TMDB calls);
 * - `?view=rail`: the dashboard's "Award winners" rail, newest first, with
 *   TMDB artwork.
 * Winner lists change once a year: the CDN keeps both a day (stale up to a
 * week); a Wikidata failure is a 502 cached for 5 minutes.
 */
type Body = { index: AwardIndex } | AwardRailPage | { error: string };

const OK_CACHE = { "Cache-Control": "public, s-maxage=86400, stale-while-revalidate=604800" };
const FAIL_CACHE = { "Cache-Control": "public, s-maxage=300" };

export async function GET(req: NextRequest): Promise<NextResponse<Body>> {
  const blocked = guardPublicApi(req);
  if (blocked) return blocked as NextResponse<Body>;
  const view = req.nextUrl.searchParams.get("view");

  if (view === "index") {
    const index = await getAwardIndex();
    return index
      ? NextResponse.json({ index }, { headers: OK_CACHE })
      : NextResponse.json({ error: "Award list unavailable" }, { status: 502, headers: FAIL_CACHE });
  }
  if (view === "rail") {
    const rawOffset = req.nextUrl.searchParams.get("offset") ?? "0";
    const rawLimit = req.nextUrl.searchParams.get("limit") ?? "40";
    if (!/^\d+$/.test(rawOffset) || !/^\d+$/.test(rawLimit)) {
      return NextResponse.json({ error: "Invalid award page" }, { status: 400 });
    }
    const offset = Number(rawOffset);
    const limit = Number(rawLimit);
    if (!Number.isSafeInteger(offset) || limit < 1 || limit > 60) {
      return NextResponse.json({ error: "Invalid award page" }, { status: 400 });
    }
    const page = await getAwardRail(offset, limit);
    return page
      ? NextResponse.json(page, { headers: OK_CACHE })
      : NextResponse.json({ error: "Award list unavailable" }, { status: 502, headers: FAIL_CACHE });
  }
  return NextResponse.json({ error: "Unknown view" }, { status: 400 });
}
