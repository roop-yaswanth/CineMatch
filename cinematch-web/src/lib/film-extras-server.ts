/**
 * Server side of the movie sheet's extra facts (/api/film/extras) and the
 * Explore award shelves (/api/film/awards). Decisions live in
 * lib/film-extras-core.ts; this file only fetches.
 *
 * - MDBList (scores): MDB_LIST_API key, 1,000 requests a day for the whole
 *   site. Answers are kept 24 h per film; when the day's budget is nearly
 *   spent (x-ratelimit-remaining) or MDBList answers 429, calls pause until
 *   its reset time and the sheet falls back to what it always showed (our
 *   own IMDb rating, plus Wikidata's links to the review sites).
 * - Wikidata (SPARQL) and Wikipedia (REST page summary): no key; both ask
 *   for a descriptive User-Agent. Answers are kept 3 days (award
 *   winner lists too).
 * - TMDB: posters and overviews for series and award titles, 7 days.
 * Only usable answers are cached (an error throws, so a failed refresh keeps
 * the last good answer). Only TMDB ids and public titles go upstream.
 * FILM_EXTRAS_DISABLED=1 turns the whole feature off, MDBLIST_DISABLED=1
 * only the scores.
 */
import { unstable_cache } from "next/cache";

import {
  AWARD_SHELVES,
  SERIES_MAX,
  awardWinnersQuery,
  filmFactsQuery,
  hasAnyExtras,
  readAwardWinners,
  readFilmFacts,
  readMdbScores,
  readSeries,
  readWikiSummary,
  seriesQuery,
  type AwardShelfId,
  type FilmExtras,
  type FilmScore,
  type FilmSeriesEntry,
  type RawMdbMovie,
  type RawWikiSummary,
} from "@/lib/film-extras-core";

const TIMEOUT_MS = 6000;
const MDB_TTL_S = 24 * 60 * 60;
const WIKI_TTL_S = 3 * 24 * 60 * 60;
const TMDB_TTL_S = 7 * 24 * 60 * 60;

const SITE = process.env.NEXT_PUBLIC_SITE_URL || "";
/** Wikimedia's API etiquette: say who is calling and from where. */
const WIKI_AGENT = `CineMatch/1.0 (${SITE ? `${SITE}; ` : ""}movie recommendations)`;
const WIKI_HEADERS = { "User-Agent": WIKI_AGENT, "Api-User-Agent": WIKI_AGENT };

const TMDB_BEARER = process.env.TMDB_BEARER_TOKEN || "";
const MDB_KEY = process.env.MDB_LIST_API || process.env.MDBLIST_API_KEY || "";

const disabled = () => process.env.FILM_EXTRAS_DISABLED === "1";

/** Distinguishes "upstream failed" (cache briefly) from "nothing there". */
class UpstreamError extends Error {}

async function getJson(url: string, init: RequestInit = {}): Promise<{ status: number; headers: Headers; body: unknown }> {
  let res: Response;
  try {
    res = await fetch(url, { ...init, cache: "no-store", signal: AbortSignal.timeout(TIMEOUT_MS) });
  } catch (err) {
    throw new UpstreamError(String(err));
  }
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    /* empty or not JSON */
  }
  return { status: res.status, headers: res.headers, body };
}

/* ── Wikidata ─────────────────────────────────────────────────────────── */

let wikidataPausedUntil = 0;

const cachedSparql = unstable_cache(
  async (query: string): Promise<unknown> => {
    if (Date.now() < wikidataPausedUntil) throw new UpstreamError("Wikidata paused");
    const url = `https://query.wikidata.org/sparql?query=${encodeURIComponent(query)}`;
    const { status, headers, body } = await getJson(url, {
      headers: { ...WIKI_HEADERS, Accept: "application/sparql-results+json" },
    });
    if (status === 429) {
      const after = Number(headers.get("retry-after"));
      wikidataPausedUntil = Date.now() + (Number.isFinite(after) && after > 0 ? after : 60) * 1000;
    }
    if (status !== 200 || !body) throw new UpstreamError(`Wikidata ${status}`);
    return body;
  },
  ["wikidata-sparql"],
  { revalidate: WIKI_TTL_S }
);

/* ── Wikipedia ────────────────────────────────────────────────────────── */

const cachedWikiSummary = unstable_cache(
  async (title: string): Promise<RawWikiSummary | null> => {
    const url = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}?redirect=true`;
    const { status, body } = await getJson(url, { headers: { ...WIKI_HEADERS, Accept: "application/json" } });
    if (status === 404) return null;
    if (status !== 200 || !body) throw new UpstreamError(`Wikipedia ${status}`);
    return body as RawWikiSummary;
  },
  ["wikipedia-summary"],
  { revalidate: WIKI_TTL_S }
);

/* ── MDBList ──────────────────────────────────────────────────────────── */

let mdbPausedUntil = 0;
/** Leave a little of the day's budget unspent rather than hit the wall. */
const MDB_RESERVE = 25;

function mdbNoteBudget(headers: Headers, status: number) {
  const remaining = Number(headers.get("x-ratelimit-remaining"));
  const reset = Number(headers.get("x-ratelimit-reset"));
  const resetAt = Number.isFinite(reset) && reset > 1e9 ? reset * 1000 : Date.now() + 60 * 60 * 1000;
  if (status === 429 || (Number.isFinite(remaining) && remaining <= MDB_RESERVE)) {
    // Never pause longer than a day, whatever the header says.
    mdbPausedUntil = Math.min(resetAt, Date.now() + 24 * 60 * 60 * 1000);
  }
}

const cachedMdb = unstable_cache(
  async (tmdbId: number): Promise<RawMdbMovie | null> => {
    if (Date.now() < mdbPausedUntil) throw new UpstreamError("MDBList paused");
    const url = `https://api.mdblist.com/tmdb/movie/${tmdbId}?apikey=${encodeURIComponent(MDB_KEY)}`;
    const { status, headers, body } = await getJson(url, { headers: { Accept: "application/json" } });
    mdbNoteBudget(headers, status);
    if (status === 404) return null;
    if (status !== 200 || !body) throw new UpstreamError(`MDBList ${status}`);
    return body as RawMdbMovie;
  },
  ["mdblist-movie"],
  { revalidate: MDB_TTL_S }
);

async function mdbScores(tmdbId: number): Promise<{ scores: FilmScore[]; ok: boolean }> {
  if (!MDB_KEY || process.env.MDBLIST_DISABLED === "1") return { scores: [], ok: true };
  try {
    return { scores: readMdbScores(await cachedMdb(tmdbId), tmdbId), ok: true };
  } catch {
    return { scores: [], ok: false };
  }
}

/* ── TMDB briefs (series and award titles) ────────────────────────────── */

export interface TmdbBrief {
  id: number;
  title: string;
  original_title?: string;
  year?: number;
  release_date: string | null;
  poster_path?: string;
  backdrop_path?: string;
  overview?: string;
  original_language?: string;
  runtime?: number | null;
  genres: string[];
  primary_genre?: string;
}

interface RawTmdbMovie {
  id?: number;
  title?: string;
  original_title?: string;
  release_date?: string;
  poster_path?: string | null;
  backdrop_path?: string | null;
  overview?: string;
  original_language?: string;
  runtime?: number | null;
  genres?: Array<{ name?: string }>;
  adult?: boolean;
}

async function tmdbBrief(id: number): Promise<TmdbBrief | null> {
  if (!TMDB_BEARER) return null;
  try {
    const res = await fetch(`https://api.themoviedb.org/3/movie/${id}?language=en-US`, {
      headers: { Authorization: `Bearer ${TMDB_BEARER}`, accept: "application/json" },
      next: { revalidate: TMDB_TTL_S },
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    if (!res.ok) return null;
    const d = (await res.json()) as RawTmdbMovie;
    if (d.id !== id || !d.title || d.adult) return null;
    const date = d.release_date || "";
    const genres = (d.genres ?? []).map((g) => g.name).filter((n): n is string => !!n);
    return {
      id,
      title: d.title,
      original_title: d.original_title,
      year: /^\d{4}/.test(date) ? Number(date.slice(0, 4)) : undefined,
      release_date: date || null,
      poster_path: d.poster_path || undefined,
      backdrop_path: d.backdrop_path || undefined,
      overview: d.overview || undefined,
      original_language: d.original_language,
      runtime: d.runtime ?? null,
      genres,
      primary_genre: genres[0],
    };
  } catch {
    return null;
  }
}

async function mapLimit<T, R>(items: T[], limit: number, fn: (item: T) => Promise<R>): Promise<R[]> {
  const out = new Array<R>(items.length);
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const i = next++;
      out[i] = await fn(items[i]);
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  return out;
}

/* ── One film ─────────────────────────────────────────────────────────── */

export interface FilmExtrasLookup {
  extras: FilmExtras | null;
  /** "partial": some source failed, so the answer is cached briefly. */
  kind: "full" | "partial" | "none";
}

async function seriesEntries(seriesQid: string, tmdbId: number): Promise<{ order: "series" | "release"; entries: FilmSeriesEntry[] } | null> {
  const { films, order } = readSeries(await cachedSparql(seriesQuery(seriesQid)));
  const at = films.findIndex((f) => f.tmdbId === tmdbId);
  if (films.length < 2 || at < 0) return null;
  // Long franchises: a window around this film, keeping its place visible.
  const start = Math.max(0, Math.min(at - Math.floor(SERIES_MAX / 2), films.length - SERIES_MAX));
  const window = films.slice(start, start + SERIES_MAX);
  const briefs = await mapLimit(window, 6, (f) => tmdbBrief(f.tmdbId));
  const entries = window.map((f, i) => ({
    tmdbId: f.tmdbId,
    title: briefs[i]?.title || f.title,
    year: briefs[i]?.year ?? f.year,
    current: f.tmdbId === tmdbId,
    poster_path: briefs[i]?.poster_path ?? null,
    overview: briefs[i]?.overview ?? null,
  }));
  return { order, entries };
}

export async function getFilmExtras(tmdbId: number): Promise<FilmExtrasLookup> {
  if (disabled()) return { extras: null, kind: "none" };
  let partial = false;

  const [mdb, factsAnswer] = await Promise.all([
    mdbScores(tmdbId),
    cachedSparql(filmFactsQuery(tmdbId)).catch(() => {
      partial = true;
      return null;
    }),
  ]);
  if (!mdb.ok) partial = true;
  const facts = factsAnswer ? readFilmFacts(factsAnswer) : null;

  const [about, series] = await Promise.all([
    facts?.enwikiTitle
      ? cachedWikiSummary(facts.enwikiTitle)
          .then((raw) => readWikiSummary(raw, facts.enwikiUrl!))
          .catch(() => {
            partial = true;
            return null;
          })
      : null,
    facts?.series
      ? seriesEntries(facts.series.qid, tmdbId).catch(() => {
          partial = true;
          return null;
        })
      : null,
  ]);

  // Links: Wikidata's ids, then any review site only MDBList knows.
  const links = [...(facts?.links ?? [])];
  for (const s of mdb.scores) {
    const site = s.source === "tomatoes" || s.source === "popcorn" ? "rottentomatoes" : s.source;
    if (!s.url || links.some((l) => l.site === site)) continue;
    const label = site === "rottentomatoes" ? "Rotten Tomatoes" : site === "metacritic" ? "Metacritic" : site === "letterboxd" ? "Letterboxd" : "Trakt";
    links.push({ site, label, url: s.url });
  }

  const extras: FilmExtras = {
    scores: mdb.scores,
    about,
    awards: facts?.awards ?? null,
    boxOffice: facts?.boxOffice ?? null,
    budget: facts?.budget ?? null,
    series: facts?.series && series ? { name: facts.series.name, ...series } : null,
    links,
  };
  if (!hasAnyExtras(extras)) return { extras: null, kind: partial ? "partial" : "none" };
  return { extras, kind: partial ? "partial" : "full" };
}

/* ── Award shelves ────────────────────────────────────────────────────── */

export interface AwardShelfMovie extends TmdbBrief {
  tmdb_id: number;
  award_year: number | null;
}

/** null when Wikidata failed (the route caches that briefly). */
export async function getAwardShelf(id: AwardShelfId): Promise<AwardShelfMovie[] | null> {
  if (disabled() || !AWARD_SHELVES[id]) return null;
  let winners;
  try {
    winners = readAwardWinners(await cachedSparql(awardWinnersQuery(id)));
  } catch {
    return null;
  }
  const briefs = await mapLimit(winners, 8, (w) => tmdbBrief(w.tmdbId));
  return winners.flatMap((w, i) => {
    const b = briefs[i];
    return b ? [{ ...b, tmdb_id: b.id, award_year: w.awardYear }] : [];
  });
}
