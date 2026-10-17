/**
 * Server side of the movie sheet's extra facts (/api/film/extras) and the
 * award winners (/api/film/awards: the poster-pill index and the dashboard
 * rail). Decisions live in lib/film-extras-core.ts; this file only fetches.
 *
 * - MDBList (scores, budget/revenue, release dates, certification): one
 *   request per film, MDB_LIST_API key, 1,000 requests a day for the whole
 *   site. Answers are kept 24 h per film in the shared data cache, so a film
 *   costs at most one request a day however many people open it. When the
 *   day's budget is nearly spent (x-ratelimit-remaining) or MDBList answers
 *   429, calls pause until its reset time and the sheet shows our own IMDb
 *   rating alone, in the same place (Wikidata fills box office and budget).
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
  AWARD_KEYS,
  SERIES_MAX,
  awardWinnersQuery,
  buildAwardIndex,
  filmFactsQuery,
  emptyExtras,
  hasAnyExtras,
  mergeExtras,
  pickSeries,
  readAwardWinners,
  readFilmFacts,
  readMdbMovie,
  readSeries,
  readSeriesSizes,
  readWikiSummary,
  seriesQuery,
  seriesSizesQuery,
  type AwardIndex,
  type AwardKey,
  type AwardWinner,
  type ExtrasPart,
  type FilmExtras,
  type FilmSeriesEntry,
  type MdbFacts,
  type RawMdbMovie,
  type RawWikiSummary,
} from "@/lib/film-extras-core";

const TIMEOUT_MS = 6000;
/** Cold SPARQL runs take a few seconds (cached for days after). */
const SPARQL_TIMEOUT_MS = 12000;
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

async function getJson(url: string, init: RequestInit = {}, timeoutMs = TIMEOUT_MS): Promise<{ status: number; headers: Headers; body: unknown }> {
  let res: Response;
  try {
    res = await fetch(url, { ...init, cache: "no-store", signal: AbortSignal.timeout(timeoutMs) });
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
    const { status, headers, body } = await getJson(
      url,
      { headers: { ...WIKI_HEADERS, Accept: "application/sparql-results+json" } },
      SPARQL_TIMEOUT_MS
    );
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

async function mdbFacts(tmdbId: number): Promise<{ facts: MdbFacts | null; ok: boolean }> {
  if (!MDB_KEY || process.env.MDBLIST_DISABLED === "1") return { facts: null, ok: true };
  try {
    return { facts: readMdbMovie(await cachedMdb(tmdbId), tmdbId), ok: true };
  } catch {
    return { facts: null, ok: false };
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

/** The film's series, chosen among its candidates (see pickSeries). */
async function chooseSeries(facts: NonNullable<ReturnType<typeof readFilmFacts>>, tmdbId: number) {
  const cands = facts.seriesCandidates;
  if (cands.length === 0) return null;
  const [sizesAnswer, title] = await Promise.all([
    cachedSparql(seriesSizesQuery(cands.map((c) => c.qid))),
    facts.title ? Promise.resolve(facts.title) : tmdbBrief(tmdbId).then((b) => b?.title ?? null),
  ]);
  return pickSeries(cands, readSeriesSizes(sizesAnswer), title);
}

/** MDBList's half: scores, money, release dates, runtime, certification. */
async function scoresPart(tmdbId: number): Promise<{ extras: FilmExtras; partial: boolean }> {
  const mdb = await mdbFacts(tmdbId);
  const f = mdb.facts;
  return {
    extras: {
      ...emptyExtras(),
      scores: f?.scores ?? [],
      boxOffice: f?.revenue ?? null,
      budget: f?.budget ?? null,
      release: f?.release ?? null,
      runtime: f?.runtime ?? null,
      certification: f?.certification ?? null,
    },
    partial: !mdb.ok,
  };
}

/** Wikidata's and Wikipedia's half: about, awards, series, money fallback, links. */
async function factsPart(tmdbId: number): Promise<{ extras: FilmExtras; partial: boolean }> {
  let partial = false;
  const facts = await cachedSparql(filmFactsQuery(tmdbId))
    .then(readFilmFacts)
    .catch(() => {
      partial = true;
      return null;
    });
  const [about, series] = await Promise.all([
    facts?.enwikiTitle
      ? cachedWikiSummary(facts.enwikiTitle)
          .then((raw) => readWikiSummary(raw, facts.enwikiUrl!))
          .catch(() => {
            partial = true;
            return null;
          })
      : null,
    facts
      ? chooseSeries(facts, tmdbId)
          .then(async (picked) => {
            if (!picked) return null;
            const found = await seriesEntries(picked.qid, tmdbId);
            return found ? { name: picked.name, ...found } : null;
          })
          .catch(() => {
            partial = true;
            return null;
          })
      : null,
  ]);
  return {
    extras: {
      ...emptyExtras(),
      about,
      awards: facts?.awards ?? null,
      boxOffice: facts?.boxOffice ?? null,
      budget: facts?.budget ?? null,
      series,
      links: facts?.links ?? [],
    },
    partial,
  };
}

/**
 * One half of the extras (the sheet asks for both at once, so MDBList's
 * fast scores never wait on a slow Wikidata query), or both merged.
 */
export async function getFilmExtras(tmdbId: number, part: ExtrasPart | "all" = "all"): Promise<FilmExtrasLookup> {
  if (disabled()) return { extras: null, kind: "none" };
  const [sc, fa] = await Promise.all([
    part === "facts" ? null : scoresPart(tmdbId),
    part === "scores" ? null : factsPart(tmdbId),
  ]);
  const partial = !!sc?.partial || !!fa?.partial;
  const extras = part === "scores" ? sc!.extras : part === "facts" ? fa!.extras : mergeExtras(sc!.extras, fa!.extras);
  if (!extras || !hasAnyExtras(extras)) return { extras: null, kind: partial ? "partial" : "none" };
  return { extras, kind: partial ? "partial" : "full" };
}

/* ── Award winners ────────────────────────────────────────────────────── */

/** Every award's winners; null when Wikidata failed for any of them. */
async function allWinners(): Promise<Array<{ key: AwardKey; winners: AwardWinner[] }> | null> {
  try {
    return await Promise.all(
      AWARD_KEYS.map(async (key) => ({ key, winners: readAwardWinners(await cachedSparql(awardWinnersQuery(key))) }))
    );
  } catch {
    return null;
  }
}

/** TMDB id → award, for the pill on every poster. Ids only, no TMDB calls. */
export async function getAwardIndex(): Promise<AwardIndex | null> {
  if (disabled()) return {};
  const lists = await allWinners();
  return lists ? buildAwardIndex(lists) : null;
}

export interface AwardRailMovie extends TmdbBrief {
  tmdb_id: number;
  award: AwardKey;
  award_year: number | null;
}

export interface AwardRailPage {
  results: AwardRailMovie[];
  nextOffset: number | null;
}

/**
 * The dashboard's "Award winners" rail: the newest winners across all the
 * awards, each once (its highest award), with TMDB artwork. null when
 * Wikidata failed.
 */
export async function getAwardRail(offset = 0, limit = 40): Promise<AwardRailPage | null> {
  if (disabled()) return { results: [], nextOffset: null };
  const lists = await allWinners();
  if (!lists) return null;
  const index = buildAwardIndex(lists);
  const ordered = Object.entries(index)
    .map(([id, v]) => ({ tmdbId: Number(id), ...v }))
    .sort((a, b) => (b.year ?? -Infinity) - (a.year ?? -Infinity) || AWARD_KEYS.indexOf(a.award) - AWARD_KEYS.indexOf(b.award) || a.tmdbId - b.tmdbId);
  const newest = ordered.slice(offset, offset + limit);
  const briefs = await mapLimit(newest, 8, (w) => tmdbBrief(w.tmdbId));
  const results = newest.flatMap((w, i) => {
    const b = briefs[i];
    return b ? [{ ...b, tmdb_id: b.id, award: w.award, award_year: w.year }] : [];
  });
  return { results, nextOffset: offset + limit < ordered.length ? offset + limit : null };
}
