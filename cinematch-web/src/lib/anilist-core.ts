/**
 * AniList data for anime in the in-app show page: contract types and every
 * pure decision (title matching, season chain, AniList season order, episode
 * links, next-episode reconciliation, labels).
 *
 * The browser never calls AniList: /api/anilist/tv (lib/anilist-server.ts)
 * does, and returns `AnimeShowData`. The show page then lines that up with
 * the TMDB seasons it already loads, using the functions here. The rule
 * throughout is that no data beats wrong data: anything we can't verify is
 * left out and the page stays as TMDB alone would show it.
 *
 * No runtime imports and only erasable TypeScript, so the server route, the
 * client and plain `node --test` can all load this file as is.
 */

/* ── Contract (/api/anilist/tv → show page) ───────────────────────────── */

export interface AnimeStreamEpisode {
  /** Episode number as the streaming service numbers it. */
  n: number;
  title: string;
  url: string;
  site: string;
}

/** One AniList entry (usually a season or cour) in the show's sequel chain. */
export interface AnimeEntry {
  id: number;
  siteUrl: string;
  /** English title, else romaji. */
  title: string;
  year: number | null;
  status: string | null;
  /** AniList's own score, 0–100. Display only. */
  score: number | null;
  /** Episodes this entry counts for when lining up with TMDB. */
  episodes: number;
  /** Episodes aired so far. */
  aired: number;
  /** Episodes in the chain entries before this one. */
  start: number;
  /** Releasing with no announced total: runs on past `episodes` (= aired). */
  open: boolean;
  streamingEpisodes: AnimeStreamEpisode[];
}

/** An official streaming service listed on AniList for this show. */
export interface AnimeService {
  site: string;
  url: string;
  language: string | null;
  icon: string | null;
  color: string | null;
}

export interface AnimeVoice {
  id: number;
  name: string;
  image: string | null;
  siteUrl: string;
}

export interface AnimeCharacter {
  id: number;
  name: string;
  image: string | null;
  role: "MAIN" | "SUPPORTING" | "BACKGROUND";
  /** Voices in the show's original language. */
  native: AnimeVoice[];
  english: AnimeVoice[];
}

export interface AnimeTmdbRef {
  kind: "tv" | "movie";
  id: number;
  name: string;
  poster_path: string | null;
  year: number | null;
  /** Movies only: the movie page shows it and doesn't fetch it itself. */
  overview?: string | null;
}

/** A related title or a recommendation, mapped to TMDB when we can. */
export interface AnimeLink {
  anilistId: number;
  siteUrl: string;
  title: string;
  format: string | null;
  year: number | null;
  /** "Sequel", "Side story", … (null for recommendations). */
  relation: string | null;
  cover: string | null;
  tmdb: AnimeTmdbRef | null;
  /** The TMDB match is the show being viewed (e.g. an OVA in its Specials). */
  self: boolean;
}

export interface AnimeShowData {
  anilistId: number;
  siteUrl: string;
  title: string;
  format: string | null;
  source: string | null;
  season: string | null;
  seasonYear: number | null;
  /** AniList score 0–100 and list count. Display only, never a quality gate. */
  score: number | null;
  popularity: number | null;
  rankings: string[];
  tags: string[];
  studios: string[];
  trailerYoutubeId: string | null;
  /** "Japanese" | "Chinese" | "Korean": the original voice cast's language. */
  nativeLanguage: string;
  chain: AnimeEntry[];
  /** AniList's aired episode total equals TMDB's (see `countsVerified`). */
  countsVerified: boolean;
  services: AnimeService[];
  airing: { entryId: number; schedule: Array<{ episode: number; airingAt: number }> } | null;
  characters: AnimeCharacter[];
  related: AnimeLink[];
  recommendations: AnimeLink[];
}

export interface AnimeShowResponse {
  anime: AnimeShowData | null;
}

/* ── Text ─────────────────────────────────────────────────────────────── */

const LATIN_MARKS = /[̀-ͯ]/g;
const APOSTROPHES = /['’ʼ`]/g;
const NON_WORD = new RegExp("[^\\p{L}\\p{N}]+", "gu");
// Standalone roman numerals as in "-II-". Single letters (i, v, x) stay
// words: "I", "Spy x Family".
const ROMAN: Record<string, string> = { ii: "2", iii: "3", iv: "4", vi: "6", vii: "7", viii: "8", ix: "9" };

/**
 * Comparable form of a title: case, full-width forms, Latin accents,
 * apostrophes and punctuation folded away; letters and digits of every
 * script kept. Titles match only when these are equal.
 */
export function normalizeTitle(s: string): string {
  const folded = s
    .normalize("NFKC")
    .toLowerCase()
    .normalize("NFD")
    .replace(LATIN_MARKS, "")
    .normalize("NFC")
    .replace(/&/g, " and ")
    .replace(APOSTROPHES, "")
    .replace(NON_WORD, " ")
    .trim();
  if (!folded) return "";
  return folded
    .split(/\s+/)
    .map((t) => ROMAN[t] ?? t)
    .join(" ");
}

/**
 * Comparable form of a person's name: also folds long-vowel spellings
 * ("Yuuma", "Yūma", "Yuma") and word order (given/family name first).
 */
export function normalizePersonName(s: string): string {
  return normalizeTitle(s)
    .replace(/ou/g, "o")
    .replace(/uu/g, "u")
    .replace(/oo/g, "o")
    .split(" ")
    .filter(Boolean)
    .sort()
    .join(" ");
}

const tokens = (s: string) => normalizeTitle(s).split(" ").filter(Boolean);

/**
 * How well two episode titles agree, 0–1: 1 when equal after normalising,
 * 0 when their numbers differ ("Part 2" vs "Part 3" are different episodes),
 * else the word-overlap (Dice) coefficient.
 */
export function titleAgreement(a: string, b: string): number {
  const ta = tokens(a);
  const tb = tokens(b);
  if (ta.length === 0 || tb.length === 0) return 0;
  if (ta.join(" ") === tb.join(" ")) return 1;
  const nums = (t: string[]) => t.filter((w) => /^\d+$/.test(w)).sort().join(" ");
  if (nums(ta) !== nums(tb)) return 0;
  const counts = new Map<string, number>();
  for (const w of ta) counts.set(w, (counts.get(w) ?? 0) + 1);
  let shared = 0;
  for (const w of tb) {
    const left = counts.get(w) ?? 0;
    if (left > 0) {
      shared++;
      counts.set(w, left - 1);
    }
  }
  return (2 * shared) / (ta.length + tb.length);
}

/** Placeholder names ("Episode 12", "第12話") can't confirm a match. */
export function isGenericEpisodeName(name: string): boolean {
  const n = normalizeTitle(name);
  if (!n) return true;
  if (/^(?:episode|episodio|epizod|folge|capitulo|ep|eps)?\s*\d+$/.test(n)) return true;
  return /^第\d+[話话集回]$/.test(n.replace(/\s/g, ""));
}

/** "Episode 12 - The Title" → { n: 12, title: "The Title" }. */
export function parseStreamingTitle(raw: string): { n: number; title: string } | null {
  const m = /^\s*Episode\s+(\d+)\s*[-–—:]\s*(.+?)\s*$/i.exec(raw);
  if (!m) return null;
  return { n: Number(m[1]), title: m[2] };
}

/* ── Safety ───────────────────────────────────────────────────────────── */

/** Only http(s) links survive, always upgraded to https. */
export function safeHttpsUrl(raw: unknown): string | null {
  if (typeof raw !== "string" || !raw) return null;
  let u: URL;
  try {
    u = new URL(raw);
  } catch {
    return null;
  }
  if (u.protocol === "http:") u.protocol = "https:";
  if (u.protocol !== "https:") return null;
  return u.toString();
}

const ANILIST_IMAGE_ORIGIN = "https://s4.anilist.co/";

/** AniList images only (the one image origin the CSP allows for them). */
export function safeAniImage(raw: unknown): string | null {
  const url = safeHttpsUrl(raw);
  return url && url.startsWith(ANILIST_IMAGE_ORIGIN) ? url : null;
}

/** A YouTube video id for the existing trailer player, or null. */
export function safeYoutubeId(id: unknown, site: unknown): string | null {
  if (typeof site !== "string" || site.toLowerCase() !== "youtube") return null;
  return typeof id === "string" && /^[A-Za-z0-9_-]{11}$/.test(id) ? id : null;
}

/* ── Which shows count as anime ───────────────────────────────────────── */

const ANIME_COUNTRIES = new Set(["JP", "CN", "KR", "TW"]);
const LANGUAGE_COUNTRIES: Record<string, string[]> = { ja: ["JP"], zh: ["CN", "TW"], ko: ["KR"] };

/**
 * Only these shows are looked up on AniList: TMDB's Animation genre plus a
 * Japanese, Chinese or Korean origin or language. Same test on the client
 * (whether to ask) and the server (whether to spend the AniList budget).
 */
export function looksLikeAnime(show: { genres: string[]; origin_country?: string[]; original_language: string | null }): boolean {
  if (!show.genres.includes("Animation")) return false;
  if ((show.origin_country ?? []).some((c) => ANIME_COUNTRIES.has(c))) return true;
  return !!show.original_language && show.original_language in LANGUAGE_COUNTRIES;
}

/** AniList countries of origin a TMDB show may match. */
export function animeCountries(originCountry: string[], lang: string | null): string[] {
  const hits = originCountry.filter((c) => ANIME_COUNTRIES.has(c));
  if (hits.length > 0) return hits;
  return (lang && LANGUAGE_COUNTRIES[lang]) || [];
}

/* ── Labels ───────────────────────────────────────────────────────────── */

const FORMAT_LABEL: Record<string, string> = {
  TV: "TV series",
  TV_SHORT: "TV shorts",
  ONA: "Web series",
  OVA: "OVA",
  SPECIAL: "Special",
  MOVIE: "Movie",
  MUSIC: "Music video",
};

export function formatLabel(f: string | null): string | null {
  return (f && FORMAT_LABEL[f]) || null;
}

/** "LIGHT_NOVEL" → "Light novel". */
function enumLabel(v: string): string {
  const s = v.replace(/_/g, " ").toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
}

export function sourceLabel(s: string | null): string | null {
  return s ? enumLabel(s) : null;
}

/** "FALL", 2023 → "Fall 2023". */
export function seasonLabel(season: string | null, year: number | null): string | null {
  if (season) return year ? `${enumLabel(season)} ${year}` : enumLabel(season);
  return year ? String(year) : null;
}

const compact = new Intl.NumberFormat("en", { notation: "compact" });

/** 984662 → "985K". */
export function compactCount(n: number): string {
  return compact.format(n);
}

/** Seconds until airing → "in 2d 4h" / "in 3h 12m" / "in 5m" / "now". */
export function formatCountdown(seconds: number): string {
  if (seconds <= 0) return "now";
  const d = Math.floor(seconds / 86400);
  const h = Math.floor((seconds % 86400) / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  if (d > 0) return `in ${d}d ${h}h`;
  if (h > 0) return `in ${h}h ${m}m`;
  return `in ${Math.max(1, m)}m`;
}

/* ── AniList queries (server only; kept here so they can be tested) ──── */

const CANDIDATE_FIELDS = `
fragment C on Media {
  id title { romaji english native } synonyms format status episodes popularity isAdult countryOfOrigin
  startDate { year month day } nextAiringEpisode { episode airingAt }
  relations { edges { relationType node { id type format status episodes startDate { year month day } } } }
}`;

/** Up to three title searches in ONE request (aliases): AniList limits requests, not fields. */
export const ANILIST_CANDIDATES_QUERY = `
query ($a: String, $b: String, $c: String, $hasB: Boolean!, $hasC: Boolean!) {
  a: Page(perPage: 25) { media(search: $a, type: ANIME, isAdult: false) { ...C } }
  b: Page(perPage: 25) @include(if: $hasB) { media(search: $b, type: ANIME, isAdult: false) { ...C } }
  c: Page(perPage: 25) @include(if: $hasC) { media(search: $c, type: ANIME, isAdult: false) { ...C } }
}${CANDIDATE_FIELDS}`;

/** Relations of chain links the search didn't return (e.g. a movie between two seasons). */
export const ANILIST_HOP_QUERY = `
query ($ids: [Int]) { Page(perPage: 10) { media(id_in: $ids, type: ANIME, isAdult: false) { ...C } } }${CANDIDATE_FIELDS}`;

// Voices come unfiltered and are split by `languageV2`: aliasing
// voiceActors(language: …) twice returns the same language for both.
export const ANILIST_DETAILS_QUERY = `
query ($ids: [Int], $rootId: Int) {
  Page(perPage: 15) {
    media(id_in: $ids, type: ANIME, isAdult: false) {
      id siteUrl title { romaji english } format status episodes averageScore
      startDate { year month day } nextAiringEpisode { episode airingAt }
      streamingEpisodes { title url site }
      externalLinks { site url type language icon color isDisabled }
      airingSchedule(notYetAired: true, perPage: 4) { nodes { episode airingAt } }
      relations { edges { relationType node { ...L } } }
    }
  }
  root: Media(id: $rootId) {
    source season seasonYear popularity
    rankings { rank type allTime season year context format }
    tags { name rank isMediaSpoiler isGeneralSpoiler isAdult }
    studios { edges { isMain node { name isAnimationStudio } } }
    trailer { id site }
    characters(sort: [ROLE, RELEVANCE, ID], perPage: 16) {
      edges { role node { id name { full } image { medium } }
        voiceActors(sort: [RELEVANCE, ID]) { id name { full } image { medium } siteUrl languageV2 } }
    }
    recommendations(sort: [RATING_DESC, ID], perPage: 12) { nodes { mediaRecommendation { ...L } } }
  }
}
fragment L on Media { id type format isAdult siteUrl title { romaji english native } synonyms startDate { year } coverImage { medium } }`;

/* ── Matching a TMDB show to AniList ──────────────────────────────────── */

export interface AniDate {
  year: number | null;
  month: number | null;
  day: number | null;
}

/** A search result (fragment C). */
export interface AniCandidate {
  id: number;
  title: { romaji: string | null; english: string | null; native: string | null };
  synonyms: string[] | null;
  format: string | null;
  status: string | null;
  episodes: number | null;
  popularity: number | null;
  isAdult: boolean | null;
  countryOfOrigin: string | null;
  startDate: AniDate | null;
  nextAiringEpisode: { episode: number; airingAt: number } | null;
  relations: {
    edges: Array<{
      relationType: string;
      node: { id: number; type: string | null; format: string | null; status: string | null; episodes: number | null; startDate: AniDate | null };
    }>;
  } | null;
}

/** The TMDB /tv/{id}?append_to_response=alternative_titles fields we read. */
export interface RawTmdbTv {
  id?: number;
  name?: string;
  original_name?: string;
  first_air_date?: string | null;
  origin_country?: string[];
  original_language?: string | null;
  genres?: Array<{ name: string }>;
  seasons?: Array<{ season_number: number; name?: string; episode_count?: number }>;
  last_episode_to_air?: { season_number?: number; episode_number?: number; air_date?: string | null } | null;
  next_episode_to_air?: { season_number?: number; episode_number?: number; name?: string; air_date?: string | null } | null;
  alternative_titles?: { results?: Array<{ title?: string; type?: string; iso_3166_1?: string }> };
  recommendations?: { results?: Array<{ id: number }> };
}

function cleanDate(v: unknown): AniDate | null {
  const o = obj(v);
  return o ? { year: num(o.year), month: num(o.month), day: num(o.day) } : null;
}

/**
 * The candidates of a search answer (all aliased pages), shape-checked: an
 * entry without an id or title, or a relation without a node, is dropped
 * instead of failing the whole match.
 */
export function cleanCandidates(pages: unknown): AniCandidate[] {
  const out: AniCandidate[] = [];
  const seen = new Set<number>();
  for (const page of Object.values(obj(pages) ?? {})) {
    for (const m of arr(obj(page)?.media)) {
      const o = obj(m);
      const id = num(o?.id);
      const t = obj(o?.title);
      if (!o || id === null || !t || seen.has(id)) continue;
      seen.add(id);
      const edges: NonNullable<AniCandidate["relations"]>["edges"] = [];
      for (const e of arr(obj(o.relations)?.edges)) {
        const eo = obj(e);
        const node = obj(eo?.node);
        const nodeId = num(node?.id);
        const relationType = str(eo?.relationType);
        if (!node || nodeId === null || !relationType) continue;
        edges.push({
          relationType,
          node: { id: nodeId, type: str(node.type), format: str(node.format), status: str(node.status), episodes: num(node.episodes), startDate: cleanDate(node.startDate) },
        });
      }
      out.push({
        id,
        title: { romaji: str(t.romaji), english: str(t.english), native: str(t.native) },
        synonyms: arr(o.synonyms).filter((x): x is string => typeof x === "string"),
        format: str(o.format),
        status: str(o.status),
        episodes: num(o.episodes),
        popularity: num(o.popularity),
        isAdult: o.isAdult === true,
        countryOfOrigin: str(o.countryOfOrigin),
        startDate: cleanDate(o.startDate),
        nextAiringEpisode: nextAiring(o.nextAiringEpisode),
        relations: { edges },
      });
    }
  }
  return out;
}

/**
 * What an AniList HTTP answer means: its data (partial data with field
 * errors is still used), how long to pause (429 rate limit, 403 API
 * disabled), and whether it counts as an outage for the circuit breaker
 * (5xx or an unreadable 200; a 400/404 is about the request, not AniList).
 */
export function readAniListAnswer(status: number, retryAfter: string | null, body: unknown): { data: unknown; pauseSeconds: number | null; outage: boolean } {
  if (status === 429 || status === 403) {
    const s = Number(retryAfter);
    return { data: null, pauseSeconds: Number.isFinite(s) && s > 0 ? s : 60, outage: false };
  }
  if (status >= 500) return { data: null, pauseSeconds: null, outage: true };
  if (status !== 200) return { data: null, pauseSeconds: null, outage: false };
  const o = obj(body);
  if (!o) return { data: null, pauseSeconds: null, outage: true };
  return { data: obj(o.data), pauseSeconds: null, outage: false };
}

const LATIN_ONLY = new RegExp("^[\\p{Script=Latin}\\p{N}\\p{P}\\p{Zs}\\p{S}]+$", "u");

/**
 * The (up to) three AniList searches for a show: its TMDB name, its original
 * name when different, and a romanised alternative title (AniList's own
 * main title is usually the romanisation).
 */
export function candidateSearches(raw: RawTmdbTv): { a: string; b: string | null; c: string | null } {
  const a = raw.name || raw.original_name || "";
  const seen = new Set([normalizeTitle(a)]);
  const fresh = (t: string | undefined | null): t is string => !!t && !!normalizeTitle(t) && !seen.has(normalizeTitle(t));
  const b = fresh(raw.original_name) ? raw.original_name : null;
  if (b) seen.add(normalizeTitle(b));
  const alts = (raw.alternative_titles?.results ?? []).filter((t) => fresh(t.title) && LATIN_ONLY.test(t.title as string));
  const romanised = alts.find((t) => /roman|romaji/i.test(t.type ?? ""));
  const regional = alts.find((t) => ["US", "GB", "JP"].includes(t.iso_3166_1 ?? ""));
  const c = (romanised ?? regional)?.title ?? null;
  return { a, b, c };
}

/** What matching needs from a TMDB show. Absolute episode = `start + E`. */
export interface TmdbShowForMatch {
  titles: string[];
  firstAirDate: string | null;
  /** AniList countries of origin this show may have. */
  countries: string[];
  /** Regular seasons (not Specials), in order, with the episodes before each. */
  regular: Array<{ season: number; count: number; start: number }>;
  /** Episodes TMDB lists across regular seasons (aired and announced). */
  total: number;
  /** Absolute index of the last aired episode (0: none; -1: unknown). */
  airedAbs: number;
  /** Air dates ("YYYY-MM-DD") of TMDB's last aired and next episode. */
  lastAirDate: string | null;
  nextAirDate: string | null;
}

/**
 * `lastSeasonFirstEpisode` is the first episode number of the season holding
 * TMDB's last aired episode: some long runners number episodes across the
 * whole show (season 23 starting at 1156) instead of per season.
 */
export function toTmdbShowForMatch(raw: RawTmdbTv, lastSeasonFirstEpisode: number | null): TmdbShowForMatch {
  const titles: string[] = [];
  const seen = new Set<string>();
  for (const t of [raw.name, raw.original_name, ...(raw.alternative_titles?.results ?? []).map((a) => a.title)]) {
    const n = t ? normalizeTitle(t) : "";
    if (t && n && !seen.has(n)) {
      seen.add(n);
      titles.push(t);
    }
  }
  const regular: TmdbShowForMatch["regular"] = [];
  let start = 0;
  for (const s of [...(raw.seasons ?? [])].sort((a, b) => a.season_number - b.season_number)) {
    const count = s.episode_count ?? 0;
    if (s.season_number <= 0 || count <= 0) continue;
    regular.push({ season: s.season_number, count, start });
    start += count;
  }
  const last = raw.last_episode_to_air;
  let airedAbs = 0;
  if (last?.season_number != null && last.episode_number != null) {
    const s = regular.find((r) => r.season === last.season_number);
    if (!s) airedAbs = -1;
    else if (s.start > 0 && lastSeasonFirstEpisode === s.start + 1) airedAbs = last.episode_number;
    else airedAbs = s.start + last.episode_number;
  }
  return {
    titles,
    firstAirDate: raw.first_air_date || null,
    countries: animeCountries(raw.origin_country ?? [], raw.original_language ?? null),
    regular,
    total: start,
    airedAbs,
    lastAirDate: last?.air_date || null,
    nextAirDate: raw.next_episode_to_air?.air_date || null,
  };
}

const TV_LIKE = new Set(["TV", "TV_SHORT", "ONA"]);
const DAY_MS = 86_400_000;

function aniTitles(m: Pick<AniCandidate, "title" | "synonyms">): string[] {
  return [m.title?.romaji, m.title?.english, m.title?.native, ...(m.synonyms ?? [])]
    .filter((t): t is string => !!t)
    .map(normalizeTitle)
    .filter(Boolean);
}

const aniDay = (d: AniDate | null) => (d?.year && d.month && d.day ? Date.UTC(d.year, d.month - 1, d.day) : null);

function tmdbDay(s: string | null): { day: number | null; year: number | null } {
  const m = s ? /^(\d{4})-(\d{2})-(\d{2})/.exec(s) : null;
  return m ? { day: Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])), year: Number(m[1]) } : { day: null, year: null };
}

/** Days between the premieres, or null when they are too far apart to be the same show. */
function premiereGap(d: AniDate | null, tmdbDate: string | null): number | null {
  const t = tmdbDay(tmdbDate);
  const a = aniDay(d);
  if (a !== null && t.day !== null) {
    const gap = Math.abs(a - t.day) / DAY_MS;
    return gap <= 45 ? gap : null;
  }
  return d?.year && t.year && d.year === t.year ? 0 : null;
}

/**
 * The AniList entry this TMDB show starts with, or null. Requires an exact
 * normalised title match, a premiere within 45 days, a series format and a
 * matching country, so a wrong match is very unlikely; several matches →
 * the closest premiere, then the most popular.
 */
export function pickRoot(cands: AniCandidate[], tmdb: TmdbShowForMatch): AniCandidate | null {
  const wanted = new Set(tmdb.titles.map(normalizeTitle).filter(Boolean));
  let best: { m: AniCandidate; gap: number } | null = null;
  for (const m of cands) {
    if (m.isAdult || !m.format || !TV_LIKE.has(m.format)) continue;
    if (!m.countryOfOrigin || !tmdb.countries.includes(m.countryOfOrigin)) continue;
    if (!aniTitles(m).some((t) => wanted.has(t))) continue;
    const gap = premiereGap(m.startDate, tmdb.firstAirDate);
    if (gap === null) continue;
    if (!best || gap < best.gap || (gap === best.gap && (m.popularity ?? 0) > (best.m.popularity ?? 0))) best = { m, gap };
  }
  return best?.m ?? null;
}

/** Episodes an entry counts for: its total, or what has aired while releasing. */
export function resolveEpisodeCount(e: Pick<AniCandidate, "episodes" | "status" | "nextAiringEpisode">): number | null {
  if (e.episodes != null) return e.episodes;
  if (e.status === "RELEASING" && e.nextAiringEpisode) return Math.max(0, e.nextAiringEpisode.episode - 1);
  return null;
}

/** Episodes an entry has aired so far. */
export function airedCount(e: Pick<AniCandidate, "episodes" | "status" | "nextAiringEpisode">): number {
  if (e.status === "NOT_YET_RELEASED") return 0;
  if (e.nextAiringEpisode) return Math.max(0, e.nextAiringEpisode.episode - 1);
  return e.episodes ?? 0;
}

type Edge = NonNullable<AniCandidate["relations"]>["edges"][number];
const byPremiere = (a: Edge, b: Edge) => (aniDay(a.node.startDate) ?? Infinity) - (aniDay(b.node.startDate) ?? Infinity);

function sequels(m: AniCandidate, seen: Set<number>, tvLike: boolean): Edge[] {
  return (m.relations?.edges ?? [])
    .filter((e) => !!e?.node && e.relationType === "SEQUEL" && e.node.type !== "MANGA" && e.node.type !== "NOVEL" && !seen.has(e.node.id))
    .filter((e) => (tvLike ? TV_LIKE.has(e.node.format ?? "") : !TV_LIKE.has(e.node.format ?? "") && e.node.format !== "MUSIC"))
    .sort(byPremiere);
}

/** The next season after `m`: a series sequel, else one through a movie or special. */
function nextSeason(m: AniCandidate, byId: Map<number, AniCandidate>, seen: Set<number>): { next?: AniCandidate; need: number[] } {
  const direct = sequels(m, seen, true)[0];
  if (direct) {
    const full = byId.get(direct.node.id);
    return full ? { next: full, need: [] } : { need: [direct.node.id] };
  }
  const need: number[] = [];
  for (const hop of sequels(m, seen, false)) {
    const via = byId.get(hop.node.id);
    if (!via) {
      need.push(hop.node.id);
      continue;
    }
    const after = sequels(via, seen, true)[0];
    if (!after) continue;
    const full = byId.get(after.node.id);
    if (full) return { next: full, need: [] };
    need.push(after.node.id);
  }
  return { need };
}

/**
 * The show's seasons on AniList, in order, from its root: up to 12 entries,
 * until they cover every episode TMDB lists. `need` names entries whose
 * relations are required to go on (the caller fetches them and asks again).
 */
export function buildChain(root: AniCandidate, byId: Map<number, AniCandidate>, tmdbTotal: number): { chain: AniCandidate[]; need: number[] } {
  const chain = [root];
  const seen = new Set([root.id]);
  let covered = resolveEpisodeCount(root);
  let cur = root;
  while (covered !== null && covered < tmdbTotal && chain.length < 12) {
    const step = nextSeason(cur, byId, seen);
    if (!step.next) return { chain, need: step.need };
    const count = resolveEpisodeCount(step.next);
    if (count === null) break;
    chain.push(step.next);
    seen.add(step.next.id);
    covered += count;
    cur = step.next;
  }
  return { chain, need: [] };
}

const dayOf = (d: string | null) => {
  const m = d ? /^(\d{4})-(\d{2})-(\d{2})/.exec(d) : null;
  return m ? Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])) / 1000 : null;
};

/**
 * AniList and TMDB agree on how many episodes have aired. Around a weekly
 * airing the two (separately cached) sides can be one episode apart; that
 * gap is accepted only when the schedule explains it:
 * - TMDB one ahead: it counts the episode on its air date, and AniList's
 *   next airing is that same day (±1);
 * - AniList one ahead: TMDB still lists as next an episode whose date has come.
 * Anything else (e.g. a recap one side counts) is not verified.
 */
export function countsVerified(
  chain: Array<{ aired: number; status: string | null }>,
  tmdb: Pick<TmdbShowForMatch, "airedAbs" | "lastAirDate" | "nextAirDate">,
  nextAiringAt: number | null,
  nowSec: number
): boolean {
  if (tmdb.airedAbs <= 0) return false;
  const aired = chain.reduce((sum, e) => sum + e.aired, 0);
  if (aired === tmdb.airedAbs) return true;
  if (nextAiringAt === null || !chain.some((e) => e.status === "RELEASING")) return false;
  const day = 86400;
  if (tmdb.airedAbs === aired + 1) {
    const last = dayOf(tmdb.lastAirDate);
    return last !== null && nextAiringAt >= last - day && nextAiringAt <= last + 2 * day;
  }
  if (aired === tmdb.airedAbs + 1) {
    const next = dayOf(tmdb.nextAirDate);
    return next !== null && next <= nowSec + day;
  }
  return false;
}

/* ── Seasons in AniList order ─────────────────────────────────────────── */

/**
 * One entry of the season picker: a TMDB season as is, or (when AniList's
 * split is defined) a run of episodes inside one TMDB season that is one
 * AniList season. `absFrom`/`absTo` are absolute episode indexes (null: the
 * whole TMDB season).
 */
export interface SeasonChoice {
  key: string;
  tmdbSeason: number;
  /** Episodes in the TMDB regular seasons before `tmdbSeason`. */
  tmdbStart: number;
  absFrom: number | null;
  absTo: number | null;
  /** Shown episode number = absolute + displayOffset (AniList numbering). */
  displayOffset: number;
  label: string;
  count: number;
  /** The AniList season's score, only when the choice is that whole season. */
  score: number | null;
  entryId: number | null;
  wholeEntry: boolean;
  /** The choice is a whole TMDB season (all its loaded episodes belong to it). */
  wholeTmdbSeason: boolean;
}

type SeasonLike = { season_number: number; name: string; episode_count: number };

function tmdbChoices(seasons: SeasonLike[], tmdbLabel: (s: SeasonLike) => string): SeasonChoice[] {
  const out: SeasonChoice[] = [];
  let start = 0;
  for (const s of [...seasons].filter((x) => x.season_number > 0).sort((a, b) => a.season_number - b.season_number)) {
    out.push({ key: `s${s.season_number}`, tmdbSeason: s.season_number, tmdbStart: start, absFrom: null, absTo: null, displayOffset: 0, label: tmdbLabel(s), count: s.episode_count, score: null, entryId: null, wholeEntry: false, wholeTmdbSeason: true });
    if (s.episode_count > 0) start += s.episode_count;
  }
  return out;
}

function specialsChoices(seasons: SeasonLike[], tmdbLabel: (s: SeasonLike) => string): SeasonChoice[] {
  return seasons
    .filter((s) => s.season_number === 0)
    .map((s) => ({ key: "s0", tmdbSeason: 0, tmdbStart: 0, absFrom: null, absTo: null, displayOffset: 0, label: tmdbLabel(s), count: s.episode_count, score: null, entryId: null, wholeEntry: false, wholeTmdbSeason: true }));
}

/**
 * The season picker's entries. AniList's split wins where it is finer and
 * the two sides agree (counts verified, and no AniList season boundary
 * crosses a TMDB one or vice versa); otherwise TMDB's seasons, as before.
 * Specials always stay last, untouched.
 */
export function seasonChoices(seasons: SeasonLike[], anime: Pick<AnimeShowData, "chain" | "countsVerified"> | null, tmdbLabel: (s: SeasonLike) => string): SeasonChoice[] {
  const fallback = [...tmdbChoices(seasons, tmdbLabel), ...specialsChoices(seasons, tmdbLabel)];
  if (!anime?.countsVerified || anime.chain.length === 0) return fallback;

  const tmdb = tmdbChoices(seasons, tmdbLabel)
    .filter((c) => c.count > 0)
    .map((c) => ({ choice: c, season: seasons.find((s) => s.season_number === c.tmdbSeason)!, from: c.tmdbStart + 1, to: c.tmdbStart + c.count }));
  const total = tmdb.length > 0 ? tmdb[tmdb.length - 1].to : 0;
  // A releasing entry with no announced total owns every episode TMDB lists after it.
  const entries = anime.chain
    .map((e, i) => ({ e, from: e.start + 1, to: e.open && i === anime.chain.length - 1 ? total : Math.min(e.start + e.episodes, total) }))
    .filter((r) => r.from <= r.to);
  if (total === 0 || entries.length === 0) return fallback;

  // Nesting: every overlap is empty, the whole TMDB season or the whole entry.
  for (const t of tmdb) {
    for (const r of entries) {
      const lo = Math.max(t.from, r.from);
      const hi = Math.min(t.to, r.to);
      if (lo > hi) continue;
      const wholeT = lo === t.from && hi === t.to;
      const wholeR = lo === r.from && hi === r.to;
      if (!wholeT && !wholeR) return fallback;
    }
  }

  const cuts = new Set<number>();
  for (const t of tmdb) cuts.add(t.from);
  for (const r of entries) {
    cuts.add(r.from);
    if (r.to < total) cuts.add(r.to + 1);
  }
  const starts = [...cuts].sort((a, b) => a - b);
  const out: SeasonChoice[] = [];
  starts.forEach((from, i) => {
    const to = (starts[i + 1] ?? total + 1) - 1;
    const t = tmdb.find((x) => from >= x.from && from <= x.to)!;
    const r = entries.find((x) => from >= x.from && from <= x.to) ?? null;
    const wholeEntry = !!r && r.from === from && r.to === to;
    const wholeTmdbSeason = t.from === from && t.to === to;
    out.push({
      key: `a${from}`,
      tmdbSeason: t.choice.tmdbSeason,
      tmdbStart: t.choice.tmdbStart,
      absFrom: from,
      absTo: to,
      displayOffset: r ? 0 - r.e.start : 0,
      label: wholeEntry ? r!.e.title : wholeTmdbSeason ? t.choice.label : tmdbLabel({ ...t.season, episode_count: to - from + 1 }),
      count: to - from + 1,
      score: wholeEntry ? r!.e.score : null,
      entryId: r ? r.e.id : null,
      wholeEntry,
      wholeTmdbSeason,
    });
  });
  return [...out, ...specialsChoices(seasons, tmdbLabel)];
}

/**
 * How many seasons the picker shows, for the header's "N seasons": null
 * when the picker lists TMDB's own seasons (the caller keeps TMDB's count).
 * On AniList's split each AniList season counts once, however many TMDB
 * seasons or arcs the picker cuts it into; episodes no AniList season
 * covers count per picker entry. Specials never count.
 */
export function pickerSeasonCount(choices: SeasonChoice[]): number | null {
  const regular = choices.filter((c) => c.tmdbSeason > 0);
  if (!regular.some((c) => c.absFrom !== null)) return null;
  return new Set(regular.map((c) => (c.entryId !== null ? `e${c.entryId}` : c.key))).size;
}

/**
 * A loaded TMDB season's episodes for one picker entry, with each one's
 * absolute index (0 for Specials) and the number to show. Some shows number
 * episodes across the whole show (season 4 = 92…130), detected from the
 * season's first episode.
 */
export function choiceEpisodes<E extends { id: number; episode_number: number; name: string }>(choice: SeasonChoice, episodes: E[]): Array<{ ep: E; absolute: number; display: number }> {
  if (episodes.length === 0) return [];
  const first = Math.min(...episodes.map((e) => e.episode_number));
  const continued = choice.tmdbStart > 0 && first === choice.tmdbStart + 1;
  // Show-wide numbers that don't line up with TMDB's season counts: keep TMDB's own.
  const misaligned = !continued && choice.tmdbStart > 0 && first > choice.count;
  return episodes
    .map((ep) => {
      const absolute = choice.tmdbSeason === 0 ? 0 : continued || misaligned ? ep.episode_number : choice.tmdbStart + ep.episode_number;
      const display = choice.entryId === null || misaligned ? ep.episode_number : absolute + choice.displayOffset;
      return { ep, absolute, display };
    })
    // A whole TMDB season keeps all its episodes; only AniList parts of one are cut.
    .filter((r) => choice.absFrom === null || choice.wholeTmdbSeason || (r.absolute >= choice.absFrom && r.absolute <= (choice.absTo ?? Infinity)));
}

/* ── Episode links ────────────────────────────────────────────────────── */

const EPISODE_TITLE_MIN = 0.6;

/**
 * Official episode pages for TMDB episodes, keyed by TMDB episode id. The
 * number only narrows the search (same place in the episode's AniList
 * season, counted within it or across the show, ±2); the titles must agree,
 * so a wrong or copied episode list on AniList links nothing. Each page is
 * used once.
 */
export function matchEpisodeLinks(rows: Array<{ ep: { id: number; name: string }; absolute: number }>, chain: AnimeEntry[]): Map<number, { url: string; site: string }> {
  const pool: Array<{ entry: number; n: number; title: string; url: string; site: string }> = [];
  const seenUrls = new Set<string>();
  chain.forEach((e, entry) => {
    for (const s of e.streamingEpisodes) {
      if (seenUrls.has(s.url)) continue;
      seenUrls.add(s.url);
      pool.push({ entry, ...s });
    }
  });
  const links = new Map<number, { url: string; site: string }>();
  if (pool.length === 0) return links;
  const used = new Set<string>();
  for (const { ep, absolute } of rows) {
    if (absolute <= 0 || isGenericEpisodeName(ep.name)) continue;
    const i = chain.findIndex((e) => absolute > e.start && (e.open || absolute <= e.start + e.episodes));
    if (i < 0) continue;
    const local = absolute - chain[i].start;
    let best: { p: (typeof pool)[number]; rank: number } | null = null;
    // Only the AniList season this episode belongs to: another season's list
    // can hold a similar title under the same number.
    for (const p of pool) {
      if (p.entry !== i || used.has(p.url)) continue;
      const exact = p.n === local || p.n === absolute;
      const near = Math.abs(p.n - local) <= 2 || Math.abs(p.n - absolute) <= 2;
      if (!exact && !near) continue;
      const agreement = titleAgreement(ep.name, p.title);
      if (exact ? agreement < EPISODE_TITLE_MIN : agreement < 1) continue;
      const rank = agreement + (exact ? 1 : 0);
      if (!best || rank > best.rank) best = { p, rank };
    }
    if (best) {
      used.add(best.p.url);
      links.set(ep.id, { url: best.p.url, site: best.p.site });
    }
  }
  return links;
}

/* ── Next episode ─────────────────────────────────────────────────────── */

export interface NextEpisodeView {
  label: string;
  /** TMDB's name for the episode, when it is the same one. */
  name: string | null;
  airingAt: number;
  later: Array<{ label: string; airingAt: number }>;
  /** "Fridays 11:00 AM" when episodes come weekly. */
  weekly: string | null;
}

/** Scheduled episodes still to come (cached data can hold aired ones). */
export function upcomingAiring(airing: AnimeShowData["airing"], nowSec: number): Array<{ episode: number; airingAt: number }> {
  if (!airing) return [];
  return airing.schedule.filter((s) => s.airingAt > nowSec).sort((a, b) => a.airingAt - b.airingAt).slice(0, 4);
}

/** The view's airings still ahead, first one carrying TMDB's name (empty: show TMDB's block). */
export function pendingAirings(view: NextEpisodeView, nowSec: number): Array<{ label: string; name: string | null; airingAt: number }> {
  return [{ label: view.label, name: view.name, airingAt: view.airingAt }, ...view.later.map((l) => ({ ...l, name: null }))].filter((i) => i.airingAt > nowSec);
}

const WEEK_S = 7 * 86400;

/** The weekly slot in local time, only when the schedule really is weekly. */
export function weeklySlot(schedule: Array<{ airingAt: number }>, timeZone?: string): string | null {
  if (schedule.length < 2) return null;
  for (let i = 1; i < schedule.length; i++) {
    if (Math.abs(schedule[i].airingAt - schedule[i - 1].airingAt - WEEK_S) > 3600) return null;
  }
  const at = new Date(schedule[0].airingAt * 1000);
  const day = new Intl.DateTimeFormat("en-US", { weekday: "long", timeZone }).format(at);
  const time = new Intl.DateTimeFormat("en-US", { hour: "numeric", minute: "2-digit", timeZone }).format(at).replace(/ /g, " ");
  return `${day}s ${time}`;
}

function localDay(sec: number, timeZone?: string): number {
  const [y, m, d] = new Intl.DateTimeFormat("en-CA", { year: "numeric", month: "2-digit", day: "2-digit", timeZone })
    .format(new Date(sec * 1000))
    .split("-")
    .map(Number);
  return Date.UTC(y, m - 1, d);
}

/** Absolute index of a TMDB S·E, guessing continued numbering when E exceeds the season. */
function tmdbAbsolute(se: { season_number: number; episode_number: number }, choices: SeasonChoice[]): number | null {
  const parts = choices.filter((c) => c.tmdbSeason === se.season_number && se.season_number > 0);
  if (parts.length === 0) return null;
  const count = parts.reduce((n, c) => n + c.count, 0);
  return se.episode_number > count ? se.episode_number : parts[0].tmdbStart + se.episode_number;
}

/**
 * The "Next episode" block with AniList's exact time, or null for TMDB's
 * block as today. Episode numbers follow the season picker when AniList and
 * TMDB agree; otherwise AniList's time is only added when both point at the
 * same day.
 */
export function reconcileNext(
  show: { next_episode: { season_number: number; episode_number: number; name: string | null; air_date: string | null } | null },
  anime: AnimeShowData,
  choices: SeasonChoice[],
  nowSec: number,
  timeZone?: string
): NextEpisodeView | null {
  const upcoming = upcomingAiring(anime.airing, nowSec);
  const entry = anime.airing ? anime.chain.find((e) => e.id === anime.airing!.entryId) : undefined;
  if (upcoming.length === 0 || !entry) return null;
  const weekly = weeklySlot(upcoming, timeZone);
  const tmdbNext = show.next_episode;
  const regular = choices.filter((c) => c.tmdbSeason > 0);

  if (anime.countsVerified && regular.some((c) => c.entryId !== null)) {
    const mine = regular.filter((c) => c.entryId === entry.id);
    const k = mine.length === 1 && mine[0].wholeEntry ? regular.indexOf(mine[0]) + 1 : null;
    const label = (episode: number) => (k ? `S${k} · E${episode}` : mine.length > 1 ? `Episode ${episode}` : `Episode ${episode} · ${entry.title}`);
    const nextAbs = tmdbNext ? tmdbAbsolute(tmdbNext, choices) : null;
    return {
      label: label(upcoming[0].episode),
      name: tmdbNext && nextAbs === entry.start + upcoming[0].episode ? tmdbNext.name : null,
      airingAt: upcoming[0].airingAt,
      later: upcoming.slice(1).map((s) => ({ label: label(s.episode), airingAt: s.airingAt })),
      weekly,
    };
  }

  if (!tmdbNext) {
    return {
      label: `Episode ${upcoming[0].episode} · ${entry.title}`,
      name: null,
      airingAt: upcoming[0].airingAt,
      later: upcoming.slice(1).map((s) => ({ label: `Episode ${s.episode}`, airingAt: s.airingAt })),
      weekly,
    };
  }
  const tmdbDay = tmdbNext.air_date ? /^(\d{4})-(\d{2})-(\d{2})/.exec(tmdbNext.air_date) : null;
  if (!tmdbDay) return null;
  const gap = Math.abs(localDay(upcoming[0].airingAt, timeZone) - Date.UTC(Number(tmdbDay[1]), Number(tmdbDay[2]) - 1, Number(tmdbDay[3])));
  if (gap > DAY_MS) return null;
  const s = tmdbNext.season_number;
  return {
    label: `S${s} · E${tmdbNext.episode_number}`,
    name: tmdbNext.name,
    airingAt: upcoming[0].airingAt,
    later: upcoming.slice(1).map((x, i) => ({ label: `S${s} · E${tmdbNext.episode_number + i + 1}`, airingAt: x.airingAt })),
    weekly,
  };
}

/* ── Where to watch, people, facts ────────────────────────────────────── */

const serviceKey = (s: string) => normalizeTitle(s).replace(/ /g, "");

/**
 * The AniList service a TMDB provider name stands for: same name, or one
 * name inside the other with a short brand word around it (≤ 6 letters).
 * A longer extra ("… Channel" add-ons) is a different product.
 */
export function matchService(providerName: string, services: AnimeService[]): AnimeService | undefined {
  const p = serviceKey(providerName);
  return services.find((s) => {
    const k = serviceKey(s.site);
    if (!p || !k) return false;
    if (p === k) return true;
    const [short, long] = p.length < k.length ? [p, k] : [k, p];
    return short.length >= 5 && long.length - short.length <= 6 && (long.startsWith(short) || long.endsWith(short));
  });
}

/**
 * AniList's link for a TMDB provider icon. AniList keeps one link per
 * service, not per country (a same-named service elsewhere can be a different
 * one), so it is used for United States listings only; other countries keep
 * TMDB's watch page.
 */
export function officialLinkFor(providerName: string, services: AnimeService[], country: string): string | undefined {
  return country.toUpperCase() === "US" ? matchService(providerName, services)?.url : undefined;
}

/** AniList services that none of TMDB's providers for this country match. */
export function unmatchedServices(providerNames: string[], services: AnimeService[]): AnimeService[] {
  return services.filter((s) => !providerNames.some((p) => matchService(p, [s])));
}

/** The TMDB cast member a voice actor is, by name. */
export function matchCastMember<C extends { id: number; name: string }>(voiceName: string, cast: C[]): C | undefined {
  const want = normalizePersonName(voiceName);
  return want ? cast.find((m) => normalizePersonName(m.name) === want) : undefined;
}

/** AniList's recommendations minus the show itself and what "More like this" (TMDB) already shows. */
export function fansAlsoWatch(recommendations: AnimeLink[], similarTvIds: number[]): AnimeLink[] {
  return recommendations.filter((r) => !r.self && !(r.tmdb?.kind === "tv" && similarTvIds.includes(r.tmdb.id)));
}

/** Studio, source, premiere and format for the credits row. */
export function animeFacts(anime: AnimeShowData): Array<{ label: string; value: string }> {
  const out: Array<{ label: string; value: string }> = [];
  if (anime.studios.length > 0) out.push({ label: anime.studios.length > 1 ? "Studios" : "Studio", value: anime.studios.join(", ") });
  const source = sourceLabel(anime.source);
  if (source) out.push({ label: "Source", value: source });
  const premiered = seasonLabel(anime.season, anime.seasonYear);
  if (premiered) out.push({ label: "Premiered", value: premiered });
  const format = formatLabel(anime.format);
  if (format) out.push({ label: "Format", value: format });
  return out;
}

/* ── Sanitizing AniList answers (server) ──────────────────────────────── */
// AniList is a third party: every field is checked before it reaches the
// page, and anything odd is dropped rather than trusted.

type Obj = Record<string, unknown>;
const obj = (v: unknown): Obj | null => (v && typeof v === "object" && !Array.isArray(v) ? (v as Obj) : null);
const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

function nextAiring(v: unknown): { episode: number; airingAt: number } | null {
  const o = obj(v);
  const episode = num(o?.episode);
  const airingAt = num(o?.airingAt);
  return episode !== null && airingAt !== null ? { episode, airingAt } : null;
}

const titleOf = (t: unknown) => str(obj(t)?.english) ?? str(obj(t)?.romaji) ?? str(obj(t)?.native) ?? "Untitled";

/** The details answer's media for the chain, in chain order, with offsets. */
export function sanitizeEntries(media: unknown[], chainIds: number[]): AnimeEntry[] {
  const byId = new Map<number, Obj>();
  for (const m of arr(media)) {
    const o = obj(m);
    const id = num(o?.id);
    if (o && id !== null) byId.set(id, o);
  }
  const out: AnimeEntry[] = [];
  let start = 0;
  for (const id of chainIds) {
    const o = byId.get(id);
    if (!o) continue;
    const counts = { episodes: num(o.episodes), status: str(o.status), nextAiringEpisode: nextAiring(o.nextAiringEpisode) };
    const episodes = resolveEpisodeCount(counts) ?? 0;
    const streamingEpisodes: AnimeStreamEpisode[] = [];
    for (const s of arr(o.streamingEpisodes)) {
      const so = obj(s);
      const parsed = parseStreamingTitle(str(so?.title) ?? "");
      const url = safeHttpsUrl(so?.url);
      const site = str(so?.site);
      if (parsed && url && site) streamingEpisodes.push({ ...parsed, url, site });
    }
    out.push({
      id,
      siteUrl: safeHttpsUrl(o.siteUrl) ?? `https://anilist.co/anime/${id}`,
      title: titleOf(o.title),
      year: num(obj(o.startDate)?.year),
      status: counts.status,
      score: num(o.averageScore),
      episodes,
      aired: airedCount(counts),
      start,
      open: counts.status === "RELEASING" && counts.episodes === null,
      streamingEpisodes,
    });
    start += episodes;
  }
  return out;
}

/** Official streaming links across the chain, newest season first, one per site and language. */
export function sanitizeServices(media: unknown[]): AnimeService[] {
  const out: AnimeService[] = [];
  const seen = new Set<string>();
  for (const m of [...arr(media)].reverse()) {
    for (const l of arr(obj(m)?.externalLinks)) {
      const o = obj(l);
      if (!o || o.type !== "STREAMING" || o.isDisabled === true) continue;
      const site = str(o.site);
      const url = safeHttpsUrl(o.url);
      if (!site || !url) continue;
      const language = str(o.language);
      const key = `${serviceKey(site)}|${language ?? ""}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const color = typeof o.color === "string" && /^#[0-9a-f]{3,8}$/i.test(o.color) ? o.color : null;
      out.push({ site, url, language, icon: safeAniImage(o.icon), color });
    }
  }
  return out;
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/**
 * At most one "rated" and one "popular" badge: the all-time rank when it is
 * top 100, else the best seasonal or yearly rank when it is top 10.
 */
export function rankingLabels(raw: unknown, format: string | null): string[] {
  const list = arr(raw)
    .map(obj)
    .filter((r): r is Obj => !!r)
    .map((r) => ({ rank: num(r.rank), type: str(r.type), allTime: r.allTime === true, season: str(r.season), year: num(r.year), context: str(r.context), format: str(r.format) }))
    .filter((r) => r.rank !== null && r.rank > 0 && r.context && (!format || !r.format || r.format === format));
  const out: string[] = [];
  for (const type of ["RATED", "POPULAR"]) {
    const ofType = list.filter((r) => r.type === type);
    const allTime = ofType.filter((r) => r.allTime && (r.rank as number) <= 100).sort((a, b) => (a.rank as number) - (b.rank as number))[0];
    const periodic = ofType
      .filter((r) => !r.allTime && (r.rank as number) <= 10)
      .sort((a, b) => (a.rank as number) - (b.rank as number) || Number(!!b.season) - Number(!!a.season))[0];
    const pick = allTime ?? periodic;
    if (!pick) continue;
    const when = pick.allTime ? "" : pick.season ? ` ${seasonLabel(pick.season, pick.year)}` : pick.year ? ` ${pick.year}` : "";
    out.push(`#${pick.rank} ${cap(pick.context as string)}${when}`);
  }
  return out;
}

/** Up to 6 strong, non-spoiler, non-adult tags. */
export function topTags(raw: unknown): string[] {
  return arr(raw)
    .map(obj)
    .filter((t): t is Obj => !!t && !!str(t.name) && (num(t.rank) ?? 0) >= 60 && t.isMediaSpoiler !== true && t.isGeneralSpoiler !== true && t.isAdult !== true)
    .sort((a, b) => (num(b.rank) ?? 0) - (num(a.rank) ?? 0))
    .slice(0, 6)
    .map((t) => str(t.name) as string);
}

const VOICE_ROLES = new Set(["MAIN", "SUPPORTING", "BACKGROUND"]);
const ROLE_ORDER: Record<string, number> = { MAIN: 0, SUPPORTING: 1, BACKGROUND: 2 };

function voicesIn(edge: Obj, matches: (lang: string) => boolean): AnimeVoice[] {
  const out: AnimeVoice[] = [];
  for (const v of arr(edge.voiceActors)) {
    const o = obj(v);
    const id = num(o?.id);
    const name = str(obj(o?.name)?.full);
    const lang = str(o?.languageV2);
    if (!o || id === null || !name || !lang || !matches(lang)) continue;
    out.push({ id, name, image: safeAniImage(obj(o.image)?.medium), siteUrl: safeHttpsUrl(o.siteUrl) ?? `https://anilist.co/staff/${id}` });
    if (out.length === 2) break;
  }
  return out;
}

/** Show-level details from the root entry. */
export function sanitizeRoot(
  root: unknown,
  /** The matched AniList entry's country of origin (decides the original voices). */
  country: string | null,
  format: string | null
): Pick<AnimeShowData, "source" | "season" | "seasonYear" | "popularity" | "rankings" | "tags" | "studios" | "trailerYoutubeId" | "characters" | "nativeLanguage"> {
  const r = obj(root);
  const nativeLanguage = country === "KR" ? "Korean" : country === "CN" || country === "TW" ? "Chinese" : "Japanese";
  const isNative = (lang: string) => lang === nativeLanguage || (nativeLanguage === "Chinese" && /mandarin|cantonese/i.test(lang));

  const characters: AnimeCharacter[] = [];
  for (const e of arr(obj(r?.characters)?.edges)) {
    const edge = obj(e);
    const node = obj(edge?.node);
    const id = num(node?.id);
    const name = str(obj(node?.name)?.full);
    if (!edge || !node || id === null || !name) continue;
    const role = str(edge.role);
    characters.push({
      id,
      name,
      image: safeAniImage(obj(node.image)?.medium),
      role: role && VOICE_ROLES.has(role) ? (role as AnimeCharacter["role"]) : "SUPPORTING",
      native: voicesIn(edge, isNative),
      english: voicesIn(edge, (lang) => lang === "English"),
    });
  }
  characters.sort((a, b) => ROLE_ORDER[a.role] - ROLE_ORDER[b.role]);

  const studios: string[] = [];
  const studioEdges = arr(obj(r?.studios)?.edges)
    .map(obj)
    .filter((s): s is Obj => !!s && obj(s.node)?.isAnimationStudio === true)
    .sort((a, b) => Number(b.isMain === true) - Number(a.isMain === true));
  for (const s of studioEdges) {
    const name = str(obj(s.node)?.name);
    if (name && !studios.includes(name)) studios.push(name);
  }

  const trailer = obj(r?.trailer);
  return {
    source: str(r?.source),
    season: str(r?.season),
    seasonYear: num(r?.seasonYear),
    popularity: num(r?.popularity),
    rankings: rankingLabels(r?.rankings, format),
    tags: topTags(r?.tags),
    studios: studios.slice(0, 3),
    trailerYoutubeId: safeYoutubeId(trailer?.id, trailer?.site),
    characters: characters.slice(0, 16),
    nativeLanguage,
  };
}

/** A related or recommended title (fragment L). */
export interface RawLinkMedia {
  id: number;
  type: string | null;
  format: string | null;
  isAdult: boolean;
  siteUrl: string;
  title: { romaji: string | null; english: string | null; native: string | null };
  synonyms: string[];
  startDate: { year: number | null } | null;
  coverImage: { medium: string | null } | null;
}

function linkMedia(v: unknown): RawLinkMedia | null {
  const o = obj(v);
  const id = num(o?.id);
  if (!o || id === null) return null;
  const t = obj(o.title);
  return {
    id,
    type: str(o.type),
    format: str(o.format),
    isAdult: o.isAdult === true,
    siteUrl: safeHttpsUrl(o.siteUrl) ?? `https://anilist.co/anime/${id}`,
    title: { romaji: str(t?.romaji), english: str(t?.english), native: str(t?.native) },
    synonyms: arr(o.synonyms).filter((s): s is string => typeof s === "string"),
    startDate: { year: num(obj(o.startDate)?.year) },
    coverImage: { medium: safeAniImage(obj(o.coverImage)?.medium) },
  };
}

const RELATION_LABEL: Record<string, string> = {
  PREQUEL: "Prequel",
  SEQUEL: "Sequel",
  SIDE_STORY: "Side story",
  SPIN_OFF: "Spin-off",
  ALTERNATIVE: "Alternative",
  PARENT: "Parent story",
  SUMMARY: "Summary",
};
const PROMO = /\b(?:PV|CM|promotional)\b/i;
const showable = (m: RawLinkMedia) =>
  m.type === "ANIME" && !m.isAdult && m.format !== "MUSIC" && ![m.title.romaji, m.title.english].some((t) => t && PROMO.test(t));

/** Related anime of the chain's entries (not the chain itself), oldest first, ≤ 12. */
export function relatedCandidates(media: unknown[], chainIds: Set<number>): Array<RawLinkMedia & { relation: string }> {
  const out: Array<RawLinkMedia & { relation: string }> = [];
  const seen = new Set<number>();
  for (const m of arr(media)) {
    for (const e of arr(obj(obj(m)?.relations)?.edges)) {
      const o = obj(e);
      const relation = RELATION_LABEL[str(o?.relationType) ?? ""];
      const node = linkMedia(o?.node);
      if (!relation || !node || chainIds.has(node.id) || seen.has(node.id) || !showable(node)) continue;
      seen.add(node.id);
      out.push({ ...node, relation });
    }
  }
  return out.sort((a, b) => (a.startDate?.year ?? 9999) - (b.startDate?.year ?? 9999)).slice(0, 12);
}

/** AniList community recommendations for the root, ≤ 10. */
export function recommendationCandidates(root: unknown): RawLinkMedia[] {
  const out: RawLinkMedia[] = [];
  for (const n of arr(obj(obj(obj(root)?.recommendations))?.nodes)) {
    const m = linkMedia(obj(n)?.mediaRecommendation);
    if (m && showable(m) && !out.some((x) => x.id === m.id)) out.push(m);
  }
  return out.slice(0, 10);
}

// AniList tells remakes apart with a year ("Title (2011)"); TMDB uses the bare title.
const YEAR_SUFFIX = /\s*\(\d{4}\)\s*$/;

/** What to search TMDB for: the English (else romaji) title without a year suffix. */
export function tmdbSearchQuery(media: RawLinkMedia): string | null {
  const t = media.title.english ?? media.title.romaji;
  return t ? t.replace(YEAR_SUFFIX, "") || t : null;
}

/** TMDB searches for a related title: with its year first (common titles), then without. */
export function tmdbSearchPaths(media: RawLinkMedia): string[] {
  const query = tmdbSearchQuery(media);
  if (!query) return [];
  const base = `/search/${media.format === "MOVIE" ? "movie" : "tv"}?query=${encodeURIComponent(query)}&include_adult=false`;
  const year = media.startDate?.year;
  return year ? [`${base}&year=${year}`, base] : [base];
}

/** A TMDB search hit is this AniList title: same name, year ±1, Animation genre. */
export function tmdbHitMatches(
  hit: { name?: string; title?: string; original_name?: string; original_title?: string; first_air_date?: string; release_date?: string; genre_ids?: number[] },
  media: RawLinkMedia
): boolean {
  const names = [hit.name, hit.title, hit.original_name, hit.original_title].filter((t): t is string => !!t).map(normalizeTitle);
  const ani = new Set(aniTitles(media));
  for (const t of [media.title.romaji, media.title.english, ...media.synonyms]) {
    if (t && YEAR_SUFFIX.test(t)) ani.add(normalizeTitle(t.replace(YEAR_SUFFIX, "")));
  }
  if (!names.some((n) => ani.has(n))) return false;
  const year = Number((hit.first_air_date || hit.release_date || "").slice(0, 4));
  const aniYear = media.startDate?.year;
  if (!year || !aniYear || Math.abs(year - aniYear) > 1) return false;
  return (hit.genre_ids ?? []).includes(16);
}

/** The releasing entry's next scheduled episodes (entry-local numbers), sorted, ≤ 4. */
export function sanitizeAiring(media: unknown[], entryId: number): AnimeShowData["airing"] {
  const m = arr(media).map(obj).find((o) => num(o?.id) === entryId);
  const schedule = arr(obj(m?.airingSchedule)?.nodes)
    .map(nextAiring)
    .filter((s): s is { episode: number; airingAt: number } => !!s)
    .sort((a, b) => a.airingAt - b.airingAt)
    .slice(0, 4);
  return schedule.length > 0 ? { entryId, schedule } : null;
}
