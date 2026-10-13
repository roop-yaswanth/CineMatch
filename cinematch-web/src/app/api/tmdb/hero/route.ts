import { NextRequest, NextResponse } from "next/server";
import { backendHeaders } from "@/lib/backendHeaders";
import { getGenreMap, tmdbCacheHeaders } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";

const TMDB_BEARER = process.env.TMDB_BEARER_TOKEN || "";
const TMDB_HEADERS = {
  Authorization: `Bearer ${TMDB_BEARER}`,
  accept: "application/json",
};

/** 12-hour epoch — deterministic rotation seed for hero selection.
 *  Every client that calls within the same 12h window gets the same epoch,
 *  so shelf logic can seed a stable shuffle without extra state. */
function heroEpoch(): number {
  return Math.floor(Date.now() / (12 * 3600 * 1000));
}

const HF_API_URL = process.env.HF_API_URL ?? "http://localhost:8000";

/* ── IMDb quality gate ────────────────────────────────────────────────────
 * TMDB trending is popularity, not quality: it happily surfaces panned
 * releases. Per the IMDb-only quality policy (cinematchproapi/quality.py),
 * a trending title reaches the billboard only if IMDb vouches for it:
 *   - confident: rating ≥ 6.4 with ≥ 5,000 votes, or
 *   - sparse votes: Bayesian-shrunk score ≥ 7.0 (m = 2,000, prior 6.5),
 *     so a genuinely loved new release still gets in.
 * Titles IMDb can't confirm are excluded, never judged by TMDB scores. */
const CONFIDENT_VOTES = 5000;
const CONFIDENT_MIN_RATING = 6.4;
const BAYES_M = 2000;
const BAYES_PRIOR = 6.5;
const BAYES_MIN = 7.0;

function passesImdbGate(rating: number, votes: number): boolean {
  if (votes >= CONFIDENT_VOTES && rating >= CONFIDENT_MIN_RATING) return true;
  const bayes = (votes / (votes + BAYES_M)) * rating + (BAYES_M / (votes + BAYES_M)) * BAYES_PRIOR;
  return bayes >= BAYES_MIN;
}

type ImdbInfo = { imdb_id: string | null; rating: number; votes: number };

/** TMDB id → IMDb id (stable; cached a week). Lets the backend look up
 *  titles newer than its catalog. */
async function imdbIdFor(tmdbId: number): Promise<string> {
  try {
    const res = await fetch(`https://api.themoviedb.org/3/movie/${tmdbId}/external_ids`, {
      headers: TMDB_HEADERS,
      next: { revalidate: 604800 },
    });
    if (!res.ok) return "";
    const id = ((await res.json()) as { imdb_id?: string | null }).imdb_id ?? "";
    return /^tt\d+$/.test(id) ? id : "";
  } catch {
    return "";
  }
}

/** IMDb rating + votes for many titles in one backend call (catalog first,
 *  live IMDb for the rest). `null` = backend unreachable or too old. */
async function imdbRatings(tmdbIds: number[]): Promise<Map<number, ImdbInfo> | null> {
  const imdbIds = await Promise.all(tmdbIds.map(imdbIdFor));
  const ids = tmdbIds.map((t, i) => (imdbIds[i] ? `${t}:${imdbIds[i]}` : String(t))).join(",");
  try {
    const headers = backendHeaders({ accept: "application/json" });
    const res = await fetch(`${HF_API_URL}/api/imdb/ratings?ids=${encodeURIComponent(ids)}`, {
      headers,
      next: { revalidate: 21600 },
      signal: AbortSignal.timeout(9000),
    });
    if (!res.ok) return null;
    const d = (await res.json()) as { items?: Record<string, { imdb_id?: string | null; rating?: number; votes?: number }> };
    const out = new Map<number, ImdbInfo>();
    for (const [k, v] of Object.entries(d.items ?? {})) {
      const rating = Number(v.rating);
      if (!Number.isFinite(rating) || rating <= 0) continue;
      out.set(Number(k), { imdb_id: v.imdb_id ?? null, rating, votes: Number(v.votes) || 0 });
    }
    return out;
  } catch {
    return null;
  }
}

interface TmdbMovie {
  id: number;
  title?: string;
  name?: string;
  original_title?: string;
  release_date?: string;
  first_air_date?: string;
  poster_path?: string | null;
  backdrop_path?: string | null;
  overview?: string;
  original_language?: string;
  vote_average?: number;
  vote_count?: number;
  genre_ids?: number[];
  popularity?: number;
}

/**
 * GET /api/tmdb/hero
 *
 * Fetches TMDB trending + now_playing movies, optionally filtered by the user's
 * preferred languages. Returns up to 20 candidates ranked by popularity, plus
 * a 12-hour epoch for deterministic client-side rotation.
 *
 * Query params:
 *   languages — comma-separated ISO 639-1 codes (e.g. "te,hi,en")
 *   region    — ISO 3166-1 country code (e.g. "IN", "US")
 */
export async function GET(req: NextRequest) {
  const blocked = guardPublicApi(req);
  if (blocked) return blocked;
  if (!TMDB_BEARER) {
    return NextResponse.json({ results: [], epoch: heroEpoch() });
  }

  const sp = req.nextUrl.searchParams;
  const languages = (sp.get("languages") || "")
    .split(",")
    .map((l) => l.trim().toLowerCase())
    .filter((l) => /^[a-z]{2}$/.test(l));
  const region = sp.get("region") || "";

  try {
    // Fetch trending (week) pages 1–2 + now_playing page 1 in parallel.
    // Week window gives broader cultural coverage than day; now_playing
    // captures recent OTT/theatrical releases that haven't trended yet.
    const regionParam = /^[A-Z]{2}$/.test(region) ? `&region=${region}` : "";
    const fetches = [
      fetch(
        `https://api.themoviedb.org/3/trending/movie/week?language=en-US&page=1`,
        { headers: TMDB_HEADERS, next: { revalidate: 43200 } }
      ),
      fetch(
        `https://api.themoviedb.org/3/trending/movie/week?language=en-US&page=2`,
        { headers: TMDB_HEADERS, next: { revalidate: 43200 } }
      ),
      fetch(
        `https://api.themoviedb.org/3/movie/now_playing?language=en-US&page=1${regionParam}`,
        { headers: TMDB_HEADERS, next: { revalidate: 43200 } }
      ),
    ];

    const [trendRes1, trendRes2, nowPlayingRes] = await Promise.all(fetches);
    const genreMap = await getGenreMap();

    const parseResults = async (res: Response): Promise<TmdbMovie[]> => {
      if (!res.ok) return [];
      const data = await res.json();
      return data.results || [];
    };

    const allRaw: TmdbMovie[] = [
      ...(await parseResults(trendRes1)),
      ...(await parseResults(trendRes2)),
      ...(await parseResults(nowPlayingRes)),
    ];

    // Deduplicate by TMDB id
    const seen = new Set<number>();
    const deduped: TmdbMovie[] = [];
    for (const m of allRaw) {
      if (seen.has(m.id)) continue;
      seen.add(m.id);
      // Require a backdrop for hero visual quality
      if (!m.backdrop_path) continue;
      // Require a poster
      if (!m.poster_path) continue;
      deduped.push(m);
    }

    // Filter by user's preferred languages (if provided).
    // If no languages are specified or filtering yields too few results (<5),
    // fall back to the full pool — better to show global trending than nothing.
    let filtered = deduped;
    if (languages.length > 0) {
      const langSet = new Set(languages);
      const langFiltered = deduped.filter(
        (m) => m.original_language && langSet.has(m.original_language)
      );
      if (langFiltered.length >= 5) {
        filtered = langFiltered;
      }
    }

    // Sort by TMDB popularity (trending signal) descending
    filtered.sort((a, b) => (b.popularity ?? 0) - (a.popularity ?? 0));

    // IMDb-verify the 24 most popular; keep up to 20 that pass, in
    // popularity order. The client picks its trending slots from these.
    const pool = filtered.slice(0, 24);
    const ratings = await imdbRatings(pool.map((m) => m.id));
    const backendDown = ratings === null;
    const top = pool
      .map((m) => ({ m, info: ratings?.get(m.id) ?? null }))
      .filter((c) => c.info && passesImdbGate(c.info.rating, c.info.votes))
      .slice(0, 20);

    const results = top.map(({ m, info }) => {
      const dateStr = m.release_date || m.first_air_date || "";
      const year = dateStr
        ? parseInt(dateStr.slice(0, 4), 10) || undefined
        : undefined;
      const genres = (m.genre_ids || [])
        .map((id) => genreMap[id])
        .filter((n): n is string => Boolean(n));
      return {
        id: m.id,
        tmdb_id: m.id,
        title: m.title || m.name || "",
        original_title: m.original_title,
        year,
        release_date: m.release_date || null,
        poster_path: m.poster_path || undefined,
        backdrop_path: m.backdrop_path || undefined,
        overview: m.overview,
        original_language: m.original_language,
        imdb_id: info!.imdb_id,
        imdb_rating: info!.rating,
        imdb_votes: info!.votes,
        genres,
        primary_genre: genres[0],
        popularity: m.popularity,
        // Flag so the client can distinguish trending from personal picks
        _trending: true,
      };
    });

    return NextResponse.json(
      { results, epoch: heroEpoch() },
      // 3-hour cache per query (languages × region), stale up to 12h while
      // refreshing. Clients take the rotation window from their own clock
      // (apiTrendingHero), so caching never delays the 12-hour reshuffle.
      // If the backend was asleep nothing could be verified: cache that
      // briefly so the billboard gets trending titles back once it wakes.
      { headers: backendDown ? tmdbCacheHeaders(60, 60) : tmdbCacheHeaders(10800, 43200) }
    );
  } catch {
    return NextResponse.json({ results: [], epoch: heroEpoch() });
  }
}
