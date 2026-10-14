const TMDB_BEARER = process.env.TMDB_BEARER_TOKEN || "";
const TMDB_HEADERS = {
  Authorization: `Bearer ${TMDB_BEARER}`,
  accept: "application/json",
};

/** TMDB list endpoints return 20 titles a page and stop at page 500. */
const TMDB_PAGE_SIZE = 20;
const TMDB_MAX_PAGE = 500;

/** Titles per logical page a caller may ask for (`per_page`): TMDB's own 20,
 *  or 40 = two TMDB pages fetched together. Anything else means 20. */
export function parsePerPage(raw: string | null): 20 | 40 {
  return raw === "40" ? 40 : 20;
}

/**
 * Fetch one logical page of `perPage` titles from a TMDB list URL (its own
 * `page` param is overwritten): page p of 40 = TMDB pages 2p-1 and 2p, fetched
 * in parallel and de-duplicated (TMDB lists shift while paging, so the same
 * title can sit on both). `total_pages` is rescaled to logical pages. Returns
 * null when the first TMDB page fails; a failed second page just shortens it.
 */
export async function fetchTmdbListPage<T extends { id: number }>(
  url: string,
  page: number,
  perPage: 20 | 40,
  revalidate: number
): Promise<{ results: T[]; page: number; total_pages: number } | null> {
  const per = perPage / TMDB_PAGE_SIZE;
  const tmdbPages = Array.from({ length: per }, (_, i) => (page - 1) * per + 1 + i).filter((p) => p <= TMDB_MAX_PAGE);
  if (tmdbPages.length === 0) return { results: [], page, total_pages: 0 };
  const responses = await Promise.all(
    tmdbPages.map(async (p) => {
      const u = new URL(url);
      u.searchParams.set("page", String(p));
      try {
        const res = await fetch(u.toString(), { headers: TMDB_HEADERS, next: { revalidate } });
        return res.ok ? ((await res.json()) as { results?: T[]; total_pages?: number }) : null;
      } catch {
        return null;
      }
    })
  );
  const first = responses[0];
  if (!first) return null;
  const seen = new Set<number>();
  const results: T[] = [];
  for (const data of responses) {
    for (const m of data?.results ?? []) {
      if (!seen.has(m.id)) {
        seen.add(m.id);
        results.push(m);
      }
    }
  }
  const tmdbTotal = Math.min(first.total_pages ?? 0, TMDB_MAX_PAGE);
  return { results, page, total_pages: Math.ceil(tmdbTotal / per) };
}

/**
 * Strict positive-integer parser for IDs coming off the URL.
 * Accepts "12345" only — rejects "12.5", "0x10", "1e5", "-3", "Infinity", "".
 * Returns null on any invalid input so callers can 400 cleanly.
 */
export function parseTmdbId(raw: string | null): number | null {
  if (!raw) return null;
  if (!/^[1-9][0-9]{0,9}$/.test(raw)) return null;
  const n = Number(raw);
  if (!Number.isSafeInteger(n) || n <= 0) return null;
  return n;
}

/**
 * Bound-checked positive integer (e.g. for `page` params).
 */
export function parseBoundedInt(raw: string | null, min: number, max: number, fallback: number): number {
  if (!raw) return fallback;
  if (!/^[0-9]{1,5}$/.test(raw)) return fallback;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < min || n > max) return fallback;
  return n;
}

/**
 * Trim + length-cap a free-text query parameter. Strips control chars.
 */
export function sanitizeQuery(raw: string | null, maxLen = 200): string {
  if (!raw) return "";
   
  return raw.replace(/[\x00-\x1F\x7F]/g, "").trim().slice(0, maxLen);
}

/**
 * Build a Cache-Control header for proxied TMDB responses.
 * - `max-age`: browser disk/memory cache TTL
 * - `s-maxage`: edge/CDN cache TTL
 * - `stale-while-revalidate`: serve stale while async refresh
 *
 * We explicitly set `public` and `max-age` so both browsers and CDNs cache user-agnostic data.
 */
export function tmdbCacheHeaders(sMaxAgeSeconds: number, swrSeconds = sMaxAgeSeconds * 24): HeadersInit {
  return {
    "Cache-Control": `public, max-age=${sMaxAgeSeconds}, s-maxage=${sMaxAgeSeconds}, stale-while-revalidate=${swrSeconds}`,
  };
}

export const REGION_TO_ISO: Record<string, string> = {
  India: "IN",
  USA: "US",
  Canada: "CA",
  UK: "GB",
};

interface TmdbGenre { id: number; name: string }

interface GenreCache { map: Record<number, string>; expires: number }

const GENRE_TTL_MS = 24 * 60 * 60 * 1000;
let movieGenreCache: GenreCache | null = null;
let movieGenrePromise: Promise<Record<number, string>> | null = null;

export async function getGenreMap(kind: "movie" | "tv" = "movie"): Promise<Record<number, string>> {
  if (kind !== "movie") return {}; // extend later
  const now = Date.now();
  if (movieGenreCache && movieGenreCache.expires > now) return movieGenreCache.map;
  if (movieGenrePromise) return movieGenrePromise;
  if (!TMDB_BEARER) return {};

  movieGenrePromise = (async () => {
    try {
      const res = await fetch(
        "https://api.themoviedb.org/3/genre/movie/list?language=en",
        { headers: TMDB_HEADERS, next: { revalidate: 86400 } }
      );
      if (!res.ok) return {};
      const data = await res.json();
      const map: Record<number, string> = {};
      for (const g of (data.genres || []) as TmdbGenre[]) map[g.id] = g.name;
      movieGenreCache = { map, expires: now + GENRE_TTL_MS };
      return map;
    } catch {
      return {};
    } finally {
      movieGenrePromise = null;
    }
  })();
  return movieGenrePromise;
}

export async function getGenreList(kind: "movie" | "tv" = "movie"): Promise<TmdbGenre[]> {
  const map = await getGenreMap(kind);
  return Object.entries(map).map(([id, name]) => ({ id: Number(id), name }));
}
