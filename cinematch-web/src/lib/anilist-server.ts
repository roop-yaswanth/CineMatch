/**
 * Server side of the anime enrichment (/api/anilist/tv): the AniList GraphQL
 * client and the steps from a TMDB show id to `AnimeShowData`. Every
 * decision lives in lib/anilist-core.ts; this file only fetches.
 *
 * AniList limits requests per IP (90/min, lately 30/min) and all our server
 * instances share that budget, so:
 * - a show costs at most 3 AniList requests (search, details, and rarely
 *   one more for a chain link the search missed), each answer kept in
 *   Next's cache for 12 h, keyed by the query and its variables. Only
 *   usable answers are kept: an error is never cached, and a failed refresh
 *   keeps serving the last good answer;
 * - a 429 or 403 (API disabled) pauses AniList calls for its Retry-After
 *   (60 s by default), and three outages in a row (5xx, timeouts) pause them
 *   for 60 s. The pause only stops new calls: cached answers are still used;
 * - ANILIST_DISABLED=1 turns the whole feature off.
 * Any failure gives `{ anime: null }`, and the show page renders from TMDB
 * alone. Nothing user-specific is ever sent upstream.
 */
import { unstable_cache } from "next/cache";

import {
  ANILIST_CANDIDATES_QUERY,
  ANILIST_DETAILS_QUERY,
  ANILIST_HOP_QUERY,
  buildChain,
  candidateSearches,
  cleanCandidates,
  countsVerified,
  looksLikeAnime,
  pickRoot,
  readAniListAnswer,
  recommendationCandidates,
  relatedCandidates,
  sanitizeAiring,
  sanitizeEntries,
  sanitizeRoot,
  sanitizeServices,
  tmdbHitMatches,
  tmdbSearchPaths,
  toTmdbShowForMatch,
  type AniCandidate,
  type AnimeLink,
  type AnimeShowData,
  type AnimeTmdbRef,
  type RawLinkMedia,
  type RawTmdbTv,
} from "@/lib/anilist-core";

const ANILIST_URL = "https://graphql.anilist.co";
const ANILIST_TTL_S = 12 * 60 * 60;
/** Same as /api/tmdb/tv; the season fetch is /api/tmdb/tv/season's URL, so it shares that cache entry. */
const TMDB_TTL_S = 6 * 60 * 60;
/** TMDB ids of related titles hardly ever change. */
const MAPPING_TTL_S = 7 * 24 * 60 * 60;
const TIMEOUT_MS = 6000;
/** Related titles not matched to TMDB by then open on AniList (answer cached briefly). */
const MAPPING_DEADLINE_MS = 5000;

const TMDB_BEARER = process.env.TMDB_BEARER_TOKEN || "";
const TMDB_HEADERS = {
  Authorization: `Bearer ${TMDB_BEARER}`,
  accept: "application/json",
};

/* ── AniList client ───────────────────────────────────────────────────── */

let pausedUntil = 0;
let failuresInARow = 0;

function pause(seconds: number) {
  pausedUntil = Date.now() + seconds * 1000;
}

function noteOutage() {
  if (++failuresInARow >= 3) {
    failuresInARow = 0;
    pause(60);
  }
}

/**
 * One AniList request, cached for 12 h. Throwing keeps a result out of the
 * cache (and, on a refresh, keeps the previous good answer), so every
 * unusable answer throws. Runs only on a miss or a refresh, which is where
 * the pause applies.
 */
const cachedAniList = unstable_cache(
  async (query: string, variables: Record<string, unknown>): Promise<unknown> => {
    if (Date.now() < pausedUntil) throw new Error("AniList paused");
    let res: Response;
    try {
      res = await fetch(ANILIST_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ query, variables }),
        cache: "no-store",
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
    } catch (err) {
      noteOutage();
      throw err;
    }
    let body: unknown = null;
    try {
      body = await res.json();
    } catch {
      /* unreadable: readAniListAnswer treats a 200 without JSON as an outage */
    }
    const answer = readAniListAnswer(res.status, res.headers.get("retry-after"), body);
    if (answer.pauseSeconds) pause(answer.pauseSeconds);
    if (answer.outage) noteOutage();
    if (!answer.data) throw new Error(`AniList ${res.status}`);
    failuresInARow = 0;
    return answer.data;
  },
  ["anilist-graphql"],
  { revalidate: ANILIST_TTL_S }
);

async function anilistQuery<T>(query: string, variables: Record<string, unknown>): Promise<T | null> {
  if (process.env.ANILIST_DISABLED === "1") return null;
  try {
    return (await cachedAniList(query, variables)) as T;
  } catch {
    return null;
  }
}

async function tmdbJson<T>(path: string, revalidate: number): Promise<T | null> {
  if (!TMDB_BEARER) return null;
  try {
    const res = await fetch(`https://api.themoviedb.org/3${path}`, {
      headers: TMDB_HEADERS,
      next: { revalidate },
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    return res.ok ? ((await res.json()) as T) : null;
  } catch {
    return null;
  }
}

/* ── Related titles → TMDB ────────────────────────────────────────────── */

interface TmdbSearchHit {
  id: number;
  name?: string;
  title?: string;
  original_name?: string;
  original_title?: string;
  first_air_date?: string;
  release_date?: string;
  genre_ids?: number[];
  poster_path?: string | null;
  overview?: string;
}

/** The TMDB title an AniList title is; `ok` is false when a TMDB search failed (not just missed). */
async function mapToTmdb(m: RawLinkMedia): Promise<{ ref: AnimeTmdbRef | null; ok: boolean }> {
  const kind = m.format === "MOVIE" ? "movie" : "tv";
  let ok = true;
  for (const path of tmdbSearchPaths(m)) {
    const found = await tmdbJson<{ results?: TmdbSearchHit[] }>(path, MAPPING_TTL_S);
    if (!found) {
      ok = false;
      continue;
    }
    const hit = (found.results ?? []).find((r) => tmdbHitMatches(r, m));
    if (!hit) continue;
    const date = hit.first_air_date || hit.release_date || "";
    const ref: AnimeTmdbRef = {
      kind,
      id: hit.id,
      name: hit.name || hit.title || m.title.english || m.title.romaji || "Untitled",
      poster_path: hit.poster_path || null,
      year: /^\d{4}/.test(date) ? Number(date.slice(0, 4)) : null,
      ...(kind === "movie" ? { overview: hit.overview || null } : {}),
    };
    return { ref, ok: true };
  }
  return { ref: null, ok };
}

/**
 * Map with at most `limit` searches in flight, for at most
 * MAPPING_DEADLINE_MS. `complete` is false when time ran out or a search
 * failed, so the caller caches that answer briefly instead of for 12 h.
 */
async function mapAll(items: RawLinkMedia[], limit = 6): Promise<{ refs: Map<number, AnimeTmdbRef | null>; complete: boolean }> {
  const refs = new Map<number, AnimeTmdbRef | null>();
  let failed = false;
  let next = 0;
  const worker = async () => {
    while (next < items.length) {
      const m = items[next++];
      if (refs.has(m.id)) continue;
      const { ref, ok } = await mapToTmdb(m);
      if (!ok) failed = true;
      refs.set(m.id, ref);
    }
  };
  const all = Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timedOut = await Promise.race([
    all.then(() => false),
    new Promise<boolean>((resolve) => {
      timer = setTimeout(() => resolve(true), MAPPING_DEADLINE_MS);
    }),
  ]);
  clearTimeout(timer);
  return { refs: new Map(refs), complete: !timedOut && !failed };
}

/* ── TMDB show id → AnimeShowData ─────────────────────────────────────── */

/** "partial": a match whose related titles weren't all matched to TMDB (time ran out or TMDB failed). */
export type AnimeLookup = { anime: AnimeShowData | null; kind: "match" | "partial" | "none" | "error" };

const NONE: AnimeLookup = { anime: null, kind: "none" };
const ERROR: AnimeLookup = { anime: null, kind: "error" };

export async function getAnimeShow(tmdbId: number): Promise<AnimeLookup> {
  try {
    const raw = await tmdbJson<RawTmdbTv>(`/tv/${tmdbId}?append_to_response=alternative_titles`, TMDB_TTL_S);
    if (!raw) return ERROR;
    const genres = (raw.genres ?? []).map((g) => g.name);
    if (!looksLikeAnime({ genres, origin_country: raw.origin_country ?? [], original_language: raw.original_language ?? null })) return NONE;

    // Long runners may number episodes across the whole show: read where the
    // last aired episode's season starts (same URL as /api/tmdb/tv/season).
    const last = raw.last_episode_to_air;
    let lastSeasonFirstEpisode: number | null = null;
    if (last?.season_number && last.season_number > 1) {
      const season = await tmdbJson<{ episodes?: Array<{ episode_number: number }> }>(`/tv/${tmdbId}/season/${last.season_number}`, TMDB_TTL_S);
      lastSeasonFirstEpisode = season?.episodes?.[0]?.episode_number ?? null;
    }
    const tmdb = toTmdbShowForMatch(raw, lastSeasonFirstEpisode);

    const s = candidateSearches(raw);
    const found = await anilistQuery<unknown>(ANILIST_CANDIDATES_QUERY, {
      a: s.a,
      b: s.b,
      c: s.c,
      hasB: !!s.b,
      hasC: !!s.c,
    });
    if (!found) return ERROR;
    const byId = new Map<number, AniCandidate>();
    for (const m of cleanCandidates(found)) byId.set(m.id, m);
    const root = pickRoot([...byId.values()], tmdb);
    if (!root) return NONE;

    let built = buildChain(root, byId, tmdb.total);
    if (built.need.length > 0) {
      const hop = await anilistQuery<unknown>(ANILIST_HOP_QUERY, { ids: built.need });
      for (const m of cleanCandidates(hop)) byId.set(m.id, m);
      built = buildChain(root, byId, tmdb.total);
    }
    const chainIds = built.chain.map((e) => e.id);

    const details = await anilistQuery<{ Page?: { media?: unknown[] }; root?: unknown }>(ANILIST_DETAILS_QUERY, { ids: chainIds, rootId: root.id });
    if (!details) return ERROR;
    const media = details.Page?.media ?? [];
    const ordered = chainIds
      .map((id) => media.find((m) => (m as { id?: unknown } | null)?.id === id))
      .filter((m): m is NonNullable<typeof m> => m != null);
    const chain = sanitizeEntries(ordered, chainIds);
    if (chain.length !== chainIds.length) return ERROR;

    const releasing = [...chain].reverse().find((e) => e.status === "RELEASING");
    const chainSet = new Set(chainIds);
    const relatedRaw = relatedCandidates(ordered, chainSet);
    const recsRaw = recommendationCandidates(details.root).filter((r) => !chainSet.has(r.id));
    const { refs: tmdbRefs, complete } = await mapAll([...relatedRaw, ...recsRaw]);
    const toLink = (m: RawLinkMedia, relation: string | null): AnimeLink => {
      const ref = tmdbRefs.get(m.id) ?? null;
      return {
        anilistId: m.id,
        siteUrl: m.siteUrl,
        title: m.title.english ?? m.title.romaji ?? m.title.native ?? "Untitled",
        format: m.format,
        year: m.startDate?.year ?? null,
        relation,
        cover: m.coverImage?.medium ?? null,
        tmdb: ref,
        self: ref?.kind === "tv" && ref.id === tmdbId,
      };
    };

    const airing = releasing ? sanitizeAiring(ordered, releasing.id) : null;
    const rootInfo = sanitizeRoot(details.root, root.countryOfOrigin, root.format);
    const anime: AnimeShowData = {
      anilistId: root.id,
      siteUrl: chain[0].siteUrl,
      title: chain[0].title,
      format: root.format,
      score: chain[0].score,
      ...rootInfo,
      chain,
      // From the details answer, the same data the offsets come from.
      countsVerified: countsVerified(chain, tmdb, airing?.schedule[0]?.airingAt ?? null, Date.now() / 1000),
      services: sanitizeServices(ordered),
      airing,
      related: relatedRaw.map((m) => toLink(m, m.relation)),
      recommendations: recsRaw.map((m) => toLink(m, null)),
    };
    return { anime, kind: complete ? "match" : "partial" };
  } catch {
    return ERROR;
  }
}
