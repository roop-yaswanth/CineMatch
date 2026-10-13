import { NextRequest, NextResponse } from "next/server";
import { parseBoundedInt, parseTmdbId, tmdbCacheHeaders } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import type { TvSeasonDetails } from "@/lib/tv";

const TMDB_BEARER = process.env.TMDB_BEARER_TOKEN || "";
const TMDB_HEADERS = {
  Authorization: `Bearer ${TMDB_BEARER}`,
  accept: "application/json",
};

const TTL_S = 6 * 60 * 60;

interface RawSeason {
  name?: string;
  overview?: string;
  air_date?: string | null;
  poster_path?: string | null;
  season_number?: number;
  episodes?: Array<{
    id: number;
    episode_number: number;
    name?: string;
    overview?: string;
    air_date?: string | null;
    runtime?: number | null;
    still_path?: string | null;
    episode_type?: string;
  }>;
}

/** One season's episode list for the in-app show page. */
export async function GET(req: NextRequest) {
  const blocked = guardPublicApi(req);
  if (blocked) return blocked;
  const id = parseTmdbId(req.nextUrl.searchParams.get("id"));
  // Season 0 is "Specials"; long-running anime can pass a hundred seasons.
  const season = parseBoundedInt(req.nextUrl.searchParams.get("season"), 0, 500, -1);
  if (!id || season < 0) return NextResponse.json({ error: "Invalid id or season" }, { status: 400 });
  if (!TMDB_BEARER) return NextResponse.json({ error: "Unavailable" }, { status: 503 });

  try {
    const res = await fetch(`https://api.themoviedb.org/3/tv/${id}/season/${season}`, {
      headers: TMDB_HEADERS,
      next: { revalidate: TTL_S },
    });
    if (res.status === 404) return NextResponse.json({ error: "Not found" }, { status: 404 });
    if (!res.ok) return NextResponse.json({ error: "Upstream error" }, { status: 502 });
    const d = (await res.json()) as RawSeason;

    const body: TvSeasonDetails = {
      season_number: d.season_number ?? season,
      name: d.name || (season === 0 ? "Specials" : `Season ${season}`),
      overview: d.overview || "",
      air_date: d.air_date || null,
      poster_path: d.poster_path || null,
      episodes: (d.episodes ?? []).map((e) => ({
        id: e.id,
        episode_number: e.episode_number,
        name: e.name || `Episode ${e.episode_number}`,
        overview: e.overview || "",
        air_date: e.air_date || null,
        runtime: e.runtime && e.runtime > 0 ? e.runtime : null,
        still_path: e.still_path || null,
        marker: e.episode_type === "finale" ? "finale" : e.episode_type === "mid_season" ? "mid_season" : null,
      })),
    };
    return NextResponse.json(body, { headers: tmdbCacheHeaders(TTL_S) });
  } catch {
    return NextResponse.json({ error: "Upstream error" }, { status: 502 });
  }
}
