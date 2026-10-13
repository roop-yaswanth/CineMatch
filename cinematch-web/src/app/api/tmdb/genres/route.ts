import { NextRequest, NextResponse } from "next/server";
import { getGenreList, tmdbCacheHeaders } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";

export async function GET(req: NextRequest) {
  const blocked = guardPublicApi(req);
  if (blocked) return blocked;
  const genres = await getGenreList("movie");
  return NextResponse.json({ genres }, { headers: tmdbCacheHeaders(86400) });
}
