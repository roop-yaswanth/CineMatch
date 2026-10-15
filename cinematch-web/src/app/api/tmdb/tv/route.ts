import { NextRequest, NextResponse } from "next/server";
import { parseTmdbId, tmdbCacheHeaders } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";
import type { TvShowDetails } from "@/lib/tv";

const TMDB_BEARER = process.env.TMDB_BEARER_TOKEN || "";
const TMDB_HEADERS = {
  Authorization: `Bearer ${TMDB_BEARER}`,
  accept: "application/json",
};

/** Airing shows change (next episode, new seasons), so cache for hours, not a day. */
const TTL_S = 6 * 60 * 60;

interface RawEpisodeRef {
  season_number?: number;
  episode_number?: number;
  name?: string;
  air_date?: string | null;
}

interface RawTv {
  id: number;
  name?: string;
  original_name?: string;
  overview?: string;
  tagline?: string;
  poster_path?: string | null;
  backdrop_path?: string | null;
  first_air_date?: string | null;
  last_air_date?: string | null;
  status?: string;
  type?: string;
  in_production?: boolean;
  original_language?: string;
  origin_country?: string[];
  genres?: Array<{ name: string }>;
  networks?: Array<{ id: number; name: string; logo_path?: string | null }>;
  created_by?: Array<{ id: number; name: string; profile_path?: string | null }>;
  number_of_seasons?: number;
  number_of_episodes?: number;
  episode_run_time?: number[];
  seasons?: Array<{
    season_number: number;
    name?: string;
    episode_count?: number;
    air_date?: string | null;
    poster_path?: string | null;
  }>;
  next_episode_to_air?: (RawEpisodeRef & { runtime?: number | null }) | null;
  last_episode_to_air?: (RawEpisodeRef & { runtime?: number | null }) | null;
  aggregate_credits?: {
    cast?: Array<{
      id: number;
      name: string;
      profile_path?: string | null;
      total_episode_count?: number;
      roles?: Array<{ character?: string; episode_count?: number }>;
    }>;
  };
  content_ratings?: { results?: Array<{ iso_3166_1: string; rating?: string }> };
  external_ids?: { imdb_id?: string | null; tvdb_id?: number | null };
  images?: {
    logos?: Array<{ file_path: string; iso_639_1?: string | null; aspect_ratio?: number }>;
    posters?: Array<{ file_path: string; iso_639_1?: string | null }>;
  };
  recommendations?: {
    results?: Array<{
      id: number;
      name?: string;
      poster_path?: string | null;
      backdrop_path?: string | null;
      first_air_date?: string | null;
      original_language?: string;
    }>;
  };
}

const yearOf = (d?: string | null) => (d && /^\d{4}/.test(d) ? Number(d.slice(0, 4)) : null);

function episodeRef(e?: RawEpisodeRef | null) {
  if (!e || e.season_number == null || e.episode_number == null) return null;
  return {
    season_number: e.season_number,
    episode_number: e.episode_number,
    name: e.name || null,
    air_date: e.air_date || null,
  };
}

/**
 * Everything the in-app show page needs in ONE TMDB call (details +
 * aggregate cast + ratings + IMDb id + images + recommendations).
 * Episodes are fetched per season on demand (/api/tmdb/tv/season).
 */
export async function GET(req: NextRequest) {
  const blocked = guardPublicApi(req);
  if (blocked) return blocked;
  const id = parseTmdbId(req.nextUrl.searchParams.get("id"));
  if (!id) return NextResponse.json({ error: "Invalid id" }, { status: 400 });
  if (!TMDB_BEARER) return NextResponse.json({ error: "Unavailable" }, { status: 503 });

  try {
    const res = await fetch(
      `https://api.themoviedb.org/3/tv/${id}?append_to_response=aggregate_credits,content_ratings,external_ids,images,recommendations&include_image_language=en,null`,
      { headers: TMDB_HEADERS, next: { revalidate: TTL_S } }
    );
    if (res.status === 404) return NextResponse.json({ error: "Not found" }, { status: 404 });
    if (!res.ok) return NextResponse.json({ error: "Upstream error" }, { status: 502 });
    const d = (await res.json()) as RawTv;

    const logos = d.images?.logos ?? [];
    const logo = logos.find((l) => l.iso_639_1 === "en") ?? logos[0];
    const posters = d.images?.posters ?? [];
    const enPoster = posters.find((p) => p.iso_639_1 === "en");

    const ratings = d.content_ratings?.results ?? [];
    const certification =
      ["US", "GB", "IN"].map((c) => ratings.find((r) => r.iso_3166_1 === c)?.rating?.trim()).find(Boolean) ||
      ratings.find((r) => r.rating?.trim())?.rating?.trim() ||
      null;

    // Typical episode length: TMDB's list is often empty for newer shows,
    // so fall back to the latest aired episode's runtime.
    const runtimes = (d.episode_run_time ?? []).filter((n) => n > 0).sort((a, b) => a - b);
    const episode_runtime =
      runtimes.length > 0
        ? runtimes[Math.floor(runtimes.length / 2)]
        : d.last_episode_to_air?.runtime && d.last_episode_to_air.runtime > 0
          ? d.last_episode_to_air.runtime
          : null;

    const body: TvShowDetails = {
      id: d.id,
      name: d.name || d.original_name || "Untitled",
      original_name: d.original_name && d.original_name !== d.name ? d.original_name : null,
      overview: d.overview || "",
      tagline: d.tagline || null,
      poster_path: enPoster?.file_path || d.poster_path || null,
      backdrop_path: d.backdrop_path || null,
      logo_path: logo?.file_path || null,
      first_air_year: yearOf(d.first_air_date),
      last_air_year: yearOf(d.last_air_date),
      status: d.status || null,
      in_production: Boolean(d.in_production),
      type: d.type || null,
      original_language: d.original_language || null,
      origin_country: (d.origin_country ?? []).filter((c) => /^[A-Z]{2}$/.test(c)),
      genres: (d.genres ?? []).map((g) => g.name),
      networks: (d.networks ?? []).slice(0, 3).map((n) => ({ id: n.id, name: n.name, logo_path: n.logo_path || null })),
      created_by: (d.created_by ?? []).slice(0, 4).map((c) => ({ id: c.id, name: c.name, profile_path: c.profile_path || null })),
      number_of_seasons: d.number_of_seasons ?? 0,
      number_of_episodes: d.number_of_episodes ?? 0,
      episode_runtime,
      certification,
      imdb_id: d.external_ids?.imdb_id || null,
      tvdb_id: d.external_ids?.tvdb_id || null,
      seasons: (d.seasons ?? [])
        .filter((s) => (s.episode_count ?? 0) > 0)
        .map((s) => ({
          season_number: s.season_number,
          name: s.name || (s.season_number === 0 ? "Specials" : `Season ${s.season_number}`),
          episode_count: s.episode_count ?? 0,
          air_year: yearOf(s.air_date),
          poster_path: s.poster_path || null,
        })),
      next_episode: episodeRef(d.next_episode_to_air),
      last_episode: episodeRef(d.last_episode_to_air),
      cast: (d.aggregate_credits?.cast ?? []).slice(0, 20).map((c) => {
        const role = [...(c.roles ?? [])].sort((a, b) => (b.episode_count ?? 0) - (a.episode_count ?? 0))[0];
        return {
          id: c.id,
          name: c.name,
          character: role?.character || null,
          profile_path: c.profile_path || null,
          episode_count: c.total_episode_count ?? null,
        };
      }),
      similar: (d.recommendations?.results ?? [])
        .filter((r) => r.poster_path)
        .slice(0, 20)
        .map((r) => ({
          id: r.id,
          name: r.name || "Untitled",
          poster_path: r.poster_path || null,
          backdrop_path: r.backdrop_path || null,
          year: yearOf(r.first_air_date),
          original_language: r.original_language || null,
        })),
    };
    return NextResponse.json(body, { headers: tmdbCacheHeaders(TTL_S) });
  } catch {
    return NextResponse.json({ error: "Upstream error" }, { status: 502 });
  }
}
