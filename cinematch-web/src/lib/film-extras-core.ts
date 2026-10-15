/**
 * Contract and decisions for the movie sheet's extra facts
 * (/api/film/extras, lib/film-extras-server.ts fetches):
 * - Rotten Tomatoes and Letterboxd scores, budget, revenue, certification
 *   and release dates from MDBList (one call per film);
 * - awards, box office, budget, series order and cross-site ids from
 *   Wikidata (SPARQL, keyed by the TMDB movie id, P4947);
 * - a short "About this film" blurb from Wikipedia's page summary.
 * Pure functions only (no runtime imports), so `node --test` can load it.
 *
 * Everything here is display-only. The IMDb-only quality policy holds:
 * none of these scores is ever a gate, a sort key or a tiebreaker.
 * No data beats wrong data: anything unexpected is dropped, never guessed.
 */

/* ── Contract ─────────────────────────────────────────────────────────── */

/** The sheet shows IMDb (ours, always first), then these two. */
export type ScoreSource = "tomatoes" | "letterboxd";

export interface FilmScore {
  source: ScoreSource;
  /** What the badge says: "94%", "4.5". */
  value: string;
  /** Tomatometer ≥ 60: the fresh tomato instead of the splat. */
  fresh?: boolean;
  votes: number | null;
  url: string | null;
}

export interface FilmRelease {
  /** ISO dates ("2026-07-29"). */
  theatrical: string | null;
  digital: string | null;
}

export interface FilmAwardGroup {
  /** "Oscars", "Cannes", … */
  family: string;
  /** Category names without the ceremony prefix: "Best Picture". */
  wins: string[];
}

export interface FilmMoney {
  amount: number;
  /** ISO 4217. */
  currency: string;
}

export interface FilmSeriesEntry {
  tmdbId: number | null;
  title: string;
  year: number | null;
  current: boolean;
  poster_path: string | null;
  overview: string | null;
}

/** Where each score badge links when MDBList has no page for it. */
export type FilmLinkSite = "wikipedia" | "letterboxd" | "rottentomatoes";

export interface FilmLink {
  site: FilmLinkSite;
  label: string;
  url: string;
}

export interface FilmAbout {
  extract: string;
  /** Wikipedia article (attribution, CC BY-SA). */
  url: string;
}

export interface FilmExtras {
  scores: FilmScore[];
  about: FilmAbout | null;
  awards: { groups: FilmAwardGroup[]; otherCount: number } | null;
  boxOffice: FilmMoney | null;
  budget: FilmMoney | null;
  release: FilmRelease | null;
  /** Fallbacks for the meta line when TMDB has none. */
  runtime: number | null;
  certification: string | null;
  /** `order`: the series' own numbering (Wikidata ordinals) or release dates. */
  series: { name: string; order: "series" | "release"; entries: FilmSeriesEntry[] } | null;
  links: FilmLink[];
}

export interface FilmExtrasResponse {
  extras: FilmExtras | null;
}

export function hasAnyExtras(e: FilmExtras): boolean {
  return (
    e.scores.length > 0 ||
    !!e.about ||
    !!e.awards ||
    !!e.boxOffice ||
    !!e.budget ||
    !!e.release ||
    !!e.series ||
    e.links.length > 0
  );
}

/** Which half of the extras a request asks for (see /api/film/extras). */
export type ExtrasPart = "scores" | "facts";

export function emptyExtras(): FilmExtras {
  return { scores: [], about: null, awards: null, boxOffice: null, budget: null, release: null, runtime: null, certification: null, series: null, links: [] };
}

/**
 * The sheet's view of both halves: MDBList's part (`scores`: scores,
 * money, release, runtime, certification) lands first, Wikidata's and
 * Wikipedia's (`facts`) when they answer. MDBList's money wins; a score
 * without its own link takes Wikidata's link to the same site.
 */
export function mergeExtras(scores: FilmExtras | null, facts: FilmExtras | null): FilmExtras | null {
  if (!scores && !facts) return null;
  const a = scores ?? emptyExtras();
  const b = facts ?? emptyExtras();
  const merged: FilmExtras = {
    scores: a.scores.map((sc) => {
      if (sc.url) return sc;
      const site: FilmLinkSite = sc.source === "tomatoes" ? "rottentomatoes" : "letterboxd";
      return { ...sc, url: b.links.find((l) => l.site === site)?.url ?? null };
    }),
    about: b.about,
    awards: b.awards,
    boxOffice: a.boxOffice ?? b.boxOffice,
    budget: a.budget ?? b.budget,
    release: a.release,
    runtime: a.runtime,
    certification: a.certification,
    series: b.series,
    links: b.links,
  };
  return hasAnyExtras(merged) ? merged : null;
}

/* ── MDBList scores ───────────────────────────────────────────────────── */

export interface RawMdbRating {
  source?: unknown;
  value?: unknown;
  score?: unknown;
  votes?: unknown;
  url?: unknown;
}

export interface RawMdbMovie {
  ids?: { tmdb?: unknown; imdb?: unknown; trakt?: unknown };
  ratings?: unknown;
  released?: unknown;
  released_digital?: unknown;
  runtime?: unknown;
  budget?: unknown;
  revenue?: unknown;
  certification?: unknown;
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown): string | null => (typeof v === "string" && v.trim() ? v.trim() : null);

/** Relative site paths from MDBList → absolute links on that site only. */
function siteUrl(base: string, path: string | null, prefix = ""): string | null {
  if (!path || !/^\/?[\w\-./%]+$/.test(path) || path.includes("..")) return null;
  const clean = path.startsWith("/") ? path : `/${path}`;
  return `${base}${prefix}${clean}`;
}

const isoDate = (v: unknown): string | null => {
  const d = str(v);
  return d && /^\d{4}-\d{2}-\d{2}$/.test(d) ? d : null;
};

export interface MdbFacts {
  scores: FilmScore[];
  budget: FilmMoney | null;
  revenue: FilmMoney | null;
  release: FilmRelease | null;
  runtime: number | null;
  certification: string | null;
}

/**
 * Everything the sheet takes from one MDBList answer. Scores: Rotten
 * Tomatoes' Tomatometer and Letterboxd only, each with real votes behind it
 * (a 100% from 3 critics is noise). Money is TMDB's, in US dollars.
 */
export function readMdbMovie(raw: RawMdbMovie | null, tmdbId: number): MdbFacts | null {
  // The answer must be about the film we asked for.
  if (!raw || num(raw.ids?.tmdb) !== tmdbId) return null;
  const scores: FilmScore[] = [];
  for (const r of Array.isArray(raw.ratings) ? (raw.ratings as RawMdbRating[]) : []) {
    const source = str(r?.source);
    const value = num(r?.value);
    const votes = num(r?.votes);
    const path = str(r?.url);
    if (!source || value == null || value <= 0 || scores.some((s) => s.source === source)) continue;
    if (source === "tomatoes" && value <= 100 && (votes ?? 0) >= 5) {
      scores.push({ source, value: `${Math.round(value)}%`, fresh: value >= 60, votes, url: siteUrl("https://www.rottentomatoes.com", path) });
    } else if (source === "letterboxd" && value <= 5 && (votes ?? 0) >= 50) {
      scores.push({ source, value: value.toFixed(1), votes, url: siteUrl("https://letterboxd.com", path) });
    }
  }
  scores.sort((a, b) => (a.source === "tomatoes" ? -1 : 1) - (b.source === "tomatoes" ? -1 : 1));
  const money = (v: unknown): FilmMoney | null => {
    const n = num(v);
    return n && n >= 1000 ? { amount: n, currency: "USD" } : null;
  };
  const theatrical = isoDate(raw.released);
  const digital = isoDate(raw.released_digital);
  const runtime = num(raw.runtime);
  const cert = str(raw.certification);
  return {
    scores,
    budget: money(raw.budget),
    revenue: money(raw.revenue),
    release: theatrical || digital ? { theatrical, digital } : null,
    runtime: runtime && runtime > 0 && runtime < 1000 ? Math.round(runtime) : null,
    certification: cert && /^[\w+\-/ ]{1,12}$/.test(cert) ? cert : null,
  };
}

/* ── Wikidata ─────────────────────────────────────────────────────────── */

export interface SparqlBinding {
  [name: string]: { type?: string; value?: string } | undefined;
}

export interface SparqlAnswer {
  results?: { bindings?: SparqlBinding[] };
}

const val = (b: SparqlBinding, k: string): string | null => str(b[k]?.value);

export function bindings(answer: unknown): SparqlBinding[] | null {
  const b = (answer as SparqlAnswer | null)?.results?.bindings;
  return Array.isArray(b) ? b : null;
}

/** Only plain decimal TMDB ids end up in a query string. */
export function sparqlTmdbLiteral(tmdbId: number): string {
  if (!Number.isSafeInteger(tmdbId) || tmdbId <= 0) throw new Error("bad id");
  return `"${tmdbId}"`;
}

/**
 * Everything about one film in one query: sitelink, cross-site ids, box
 * office/budget with their units and scope, awards won, and the series it
 * belongs to. Rows multiply across OPTIONALs, so the reader de-duplicates.
 */
// Labels: English, else Wikidata's multilingual default ("mul"), where many
// items (Iron Man, Q192724) now keep their only name.
export function filmFactsQuery(tmdbId: number): string {
  const id = sparqlTmdbLiteral(tmdbId);
  // Series: only real film series and franchises (P31/P279* film series
  // Q24856 or media franchise Q196600). "Part of the series" also holds
  // ranked lists ("BBC's 100 Greatest Films…"), which are not an order.
  return `SELECT ?film ?filmLabel ?enwiki ?lb ?rt ?award ?awardLabel ?series ?seriesLabel ?ord ?bo ?boUnit ?boPlace ?bu ?buUnit WHERE {
  ?film wdt:P4947 ${id} .
  OPTIONAL { ?enwiki schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> . }
  OPTIONAL { ?film wdt:P6127 ?lb . }
  OPTIONAL { ?film wdt:P1258 ?rt . }
  OPTIONAL { ?film wdt:P166 ?award . }
  OPTIONAL {
    ?film p:P179 ?ss . ?ss ps:P179 ?series .
    FILTER EXISTS { ?series wdt:P31/wdt:P279* ?scls . VALUES ?scls { wd:Q24856 wd:Q196600 } }
    OPTIONAL { ?ss pq:P1545 ?ord . }
  }
  OPTIONAL { ?film p:P2142 ?bs . ?bs psv:P2142 ?bv . ?bv wikibase:quantityAmount ?bo ; wikibase:quantityUnit ?boUnit . OPTIONAL { ?bs pq:P3005 ?boPlace . } }
  OPTIONAL { ?film p:P2130 ?us . ?us psv:P2130 ?uv . ?uv wikibase:quantityAmount ?bu ; wikibase:quantityUnit ?buUnit . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
} LIMIT 400`;
}

/** How many films with a TMDB id each candidate series holds. */
export function seriesSizesQuery(qids: string[]): string {
  if (qids.length === 0 || qids.some((q) => !/^Q\d{1,12}$/.test(q))) throw new Error("bad qid");
  return `SELECT ?series (COUNT(DISTINCT ?f) AS ?n) WHERE {
  VALUES ?series { ${qids.map((q) => `wd:${q}`).join(" ")} }
  ?f wdt:P179 ?series ; wdt:P4947 ?t .
} GROUP BY ?series`;
}

export function readSeriesSizes(answer: unknown): Map<string, number> {
  const out = new Map<string, number>();
  for (const r of bindings(answer) ?? []) {
    const q = qid(val(r, "series"));
    const n = Number(val(r, "n"));
    if (q && Number.isFinite(n)) out.set(q, n);
  }
  return out;
}

export interface SeriesCandidate {
  qid: string;
  name: string;
  /** This film has an ordinal in it. */
  ordered: boolean;
}

/** "The Dark Knight trilogy" → "dark knight"; "Spider-Man: No Way Home" → "spider man no way home". */
function seriesCore(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .replace(/\b(the|film|films|series|trilogy|saga|franchise|original|in|collection)\b/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * The one series to show. A film is often in several (Iron Man: Iron Man,
 * MCU, MCU Phase One, The Infinity Saga). People mean the one named like
 * the film, then one that numbers it, then the smallest (a trilogy over a
 * 35-film universe). Series with one film or more than 40 are skipped.
 */
export function pickSeries(candidates: SeriesCandidate[], sizes: Map<string, number>, filmTitle: string | null): SeriesCandidate | null {
  const title = filmTitle ? seriesCore(filmTitle) : "";
  const named = (c: SeriesCandidate) => {
    const core = seriesCore(c.name);
    return core.length >= 3 && !!title && (title.startsWith(core) || core.startsWith(title));
  };
  const usable = candidates.filter((c) => {
    const n = sizes.get(c.qid) ?? 0;
    return n >= 2 && n <= 40;
  });
  usable.sort(
    (a, b) =>
      Number(named(b)) - Number(named(a)) ||
      Number(b.ordered) - Number(a.ordered) ||
      (sizes.get(a.qid) ?? 0) - (sizes.get(b.qid) ?? 0)
  );
  return usable[0] ?? null;
}

/** The films of one series that have a TMDB id, with their order. */
export function seriesQuery(seriesQid: string): string {
  if (!/^Q\d{1,12}$/.test(seriesQid)) throw new Error("bad qid");
  return `SELECT ?film ?tmdb ?ord ?date ?filmLabel WHERE {
  ?film p:P179 ?ss . ?ss ps:P179 wd:${seriesQid} .
  OPTIONAL { ?ss pq:P1545 ?ord . }
  ?film wdt:P4947 ?tmdb .
  OPTIONAL { ?film wdt:P577 ?date . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,mul". }
} LIMIT 200`;
}

const qid = (uri: string | null): string | null => {
  const m = uri?.match(/\/entity\/(Q\d+)$/);
  return m ? m[1] : null;
};

/** Wikidata currency items we can name. Anything else is dropped. */
const CURRENCY: Record<string, string> = {
  Q4917: "USD",
  Q4916: "EUR",
  Q25224: "GBP",
  Q80524: "INR",
  Q8146: "JPY",
  Q39099: "CNY",
  Q202040: "KRW",
  Q1104069: "CAD",
  Q259502: "AUD",
  Q4730: "BRL",
  Q4734: "MXN",
};
/** "worldwide" as a box-office scope (P3005). */
const WORLDWIDE = "Q13780930";

/** Award families worth naming on the sheet, by the award's English label. */
const AWARD_FAMILIES: Array<{ family: string; match: RegExp; strip: RegExp }> = [
  { family: "Oscars", match: /^Academy Award for /, strip: /^Academy Award for / },
  { family: "Cannes", match: /^(Palme d'Or|Grand Prix \(Cannes|Cannes |Caméra d'Or|Jury Prize \(Cannes)/, strip: /^Cannes Film Festival Award for |\s*\(Cannes Film Festival\)$/ },
  { family: "Venice", match: /^(Golden Lion|Silver Lion|Grand Jury Prize \(Venice|Volpi Cup)/, strip: /\s*\(Venice Film Festival\)$/ },
  { family: "Berlinale", match: /^(Golden Bear|Silver Bear)/, strip: /^$/ },
  { family: "National Film Awards", match: /^National Film Award for /, strip: /^National Film Award for /i },
  { family: "Golden Globes", match: /^Golden Globe Award for /, strip: /^Golden Globe Award for / },
  { family: "BAFTA", match: /^BAFTA Award for /, strip: /^BAFTA Award for / },
];

function tidyCategory(label: string, strip: RegExp): string {
  const s = label.replace(strip, "").trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : label;
}

export interface FilmFacts {
  enwikiTitle: string | null;
  enwikiUrl: string | null;
  awards: FilmExtras["awards"];
  boxOffice: FilmMoney | null;
  budget: FilmMoney | null;
  /** Wikidata's English label for the film (to name-match its series). */
  title: string | null;
  /** Film series this film belongs to; `pickSeries` chooses one. */
  seriesCandidates: SeriesCandidate[];
  links: FilmLink[];
}

function pickMoney(rows: Array<{ amount: number; unit: string | null; place: string | null }>): FilmMoney | null {
  const known = rows
    .map((r) => ({ ...r, currency: r.unit ? CURRENCY[r.unit] : undefined }))
    .filter((r): r is typeof r & { currency: string } => !!r.currency && r.amount > 0);
  if (known.length === 0) return null;
  // Worldwide when the film states it; otherwise the largest figure in its
  // most common currency (domestic and worldwide totals share one unit).
  const ww = known.filter((r) => r.place === WORLDWIDE);
  const pool = ww.length > 0 ? ww : known;
  const counts = new Map<string, number>();
  for (const r of pool) counts.set(r.currency, (counts.get(r.currency) ?? 0) + 1);
  const currency = [...counts.entries()].sort((a, b) => b[1] - a[1] || (a[0] === "USD" ? -1 : 1))[0][0];
  const amount = Math.max(...pool.filter((r) => r.currency === currency).map((r) => r.amount));
  return { amount, currency };
}

export function readFilmFacts(answer: unknown): FilmFacts | null {
  const all = bindings(answer);
  if (!all || all.length === 0) return null;
  // One TMDB id should be one item. A re-release cut sometimes claims the
  // same id ("…: The More Fun Stuff Version"): the film is then the one item
  // with an English Wikipedia article. Anything less clear is dropped.
  const films = [...new Set(all.map((r) => val(r, "film")).filter((f): f is string => !!f))];
  let film = films[0];
  if (films.length > 1) {
    const withArticle = films.filter((f) => all.some((r) => val(r, "film") === f && val(r, "enwiki")));
    if (withArticle.length !== 1) return null;
    film = withArticle[0];
  }
  const rows = all.filter((r) => val(r, "film") === film);

  const enwikiUrl = rows.map((r) => val(r, "enwiki")).find((u) => !!u && u.startsWith("https://en.wikipedia.org/wiki/")) ?? null;
  const enwikiTitle = enwikiUrl ? decodeURIComponent(enwikiUrl.slice("https://en.wikipedia.org/wiki/".length)) : null;

  const awardLabels = new Map<string, string>();
  for (const r of rows) {
    const a = qid(val(r, "award"));
    const label = val(r, "awardLabel");
    if (a && label && !/^Q\d+$/.test(label)) awardLabels.set(a, label);
  }
  const groups = new Map<string, string[]>();
  let otherCount = 0;
  for (const label of awardLabels.values()) {
    const fam = AWARD_FAMILIES.find((f) => f.match.test(label));
    if (!fam) {
      otherCount++;
      continue;
    }
    const list = groups.get(fam.family) ?? [];
    const cat = tidyCategory(label, fam.strip);
    if (!list.includes(cat)) list.push(cat);
    groups.set(fam.family, list);
  }
  const ordered = AWARD_FAMILIES.map((f) => f.family)
    .filter((f) => groups.has(f))
    .map((family) => ({ family, wins: groups.get(family)! }));
  const awards = ordered.length > 0 || otherCount > 0 ? { groups: ordered, otherCount } : null;

  const moneyRows = (amountKey: string, unitKey: string, placeKey: string | null) => {
    const seen = new Set<string>();
    const out: Array<{ amount: number; unit: string | null; place: string | null }> = [];
    for (const r of rows) {
      const amount = Number(val(r, amountKey));
      if (!Number.isFinite(amount)) continue;
      const unit = qid(val(r, unitKey));
      const place = placeKey ? qid(val(r, placeKey)) : null;
      const key = `${amount}|${unit}|${place}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({ amount, unit, place });
    }
    return out;
  };
  const boxOffice = pickMoney(moneyRows("bo", "boUnit", "boPlace"));
  const budget = pickMoney(moneyRows("bu", "buUnit", null));

  const seriesCandidates: SeriesCandidate[] = [];
  for (const r of rows) {
    const q = qid(val(r, "series"));
    const name = val(r, "seriesLabel");
    if (!q || !name || /^Q\d+$/.test(name)) continue;
    const prev = seriesCandidates.find((c) => c.qid === q);
    if (prev) prev.ordered ||= !!val(r, "ord");
    else seriesCandidates.push({ qid: q, name, ordered: !!val(r, "ord") });
  }
  const filmLabel = rows.map((r) => val(r, "filmLabel")).find((v) => !!v && !/^Q\d+$/.test(v)) ?? null;

  const first = (k: string) => rows.map((r) => val(r, k)).find((v) => !!v) ?? null;
  const links: FilmLink[] = [];
  if (enwikiUrl) links.push({ site: "wikipedia", label: "Wikipedia", url: enwikiUrl });
  const lb = first("lb");
  if (lb && /^[\w-]+$/.test(lb)) links.push({ site: "letterboxd", label: "Letterboxd", url: `https://letterboxd.com/film/${lb}/` });
  const rt = first("rt");
  if (rt && /^m\/[\w-]+$/.test(rt)) links.push({ site: "rottentomatoes", label: "Rotten Tomatoes", url: `https://www.rottentomatoes.com/${rt}` });

  return { enwikiTitle, enwikiUrl, awards, boxOffice, budget, title: filmLabel, seriesCandidates, links };
}

export interface SeriesFilm {
  tmdbId: number;
  title: string;
  year: number | null;
  ord: number | null;
  date: number | null;
}

/**
 * The series' films in order: by Wikidata's ordinal when every film has a
 * numeric one, else by release date. Two films with the same TMDB id (a
 * duplicate item) keep the first.
 */
export function readSeries(answer: unknown): { films: SeriesFilm[]; order: "series" | "release" } {
  const rows = bindings(answer) ?? [];
  const byId = new Map<number, SeriesFilm>();
  for (const r of rows) {
    const tmdbRaw = val(r, "tmdb");
    if (!tmdbRaw || !/^[1-9]\d{0,9}$/.test(tmdbRaw)) continue;
    const tmdbId = Number(tmdbRaw);
    const title = val(r, "filmLabel");
    if (!title || /^Q\d+$/.test(title)) continue;
    const ordRaw = val(r, "ord");
    const ord = ordRaw && /^\d{1,3}(\.\d+)?$/.test(ordRaw) ? Number(ordRaw) : null;
    const dateRaw = val(r, "date");
    const date = dateRaw ? Date.parse(dateRaw) : NaN;
    const prev = byId.get(tmdbId);
    const film: SeriesFilm = {
      tmdbId,
      title,
      ord: prev?.ord ?? ord,
      // Earliest release date (festival premiere before the wide release).
      date: Number.isFinite(date) ? Math.min(date, prev?.date ?? Infinity) : prev?.date ?? null,
      year: null,
    };
    film.year = film.date != null ? new Date(film.date).getUTCFullYear() : null;
    byId.set(tmdbId, film);
  }
  const films = [...byId.values()];
  const allOrdered = films.length > 0 && films.every((f) => f.ord != null) && new Set(films.map((f) => f.ord)).size === films.length;
  films.sort((a, b) =>
    allOrdered ? a.ord! - b.ord! : (a.date ?? Infinity) - (b.date ?? Infinity) || a.title.localeCompare(b.title)
  );
  return { films, order: allOrdered ? "series" : "release" };
}

/** Series rails need at least two films and stay short enough to scan. */
export const SERIES_MAX = 16;

/* ── Wikipedia summary ────────────────────────────────────────────────── */

export interface RawWikiSummary {
  type?: unknown;
  extract?: unknown;
  content_urls?: { desktop?: { page?: unknown } };
}

/**
 * The page summary's lead paragraph. Disambiguation pages and stubs are
 * dropped; a lead shorter than TMDB's overview usually adds nothing.
 */
export function readWikiSummary(raw: RawWikiSummary | null, fallbackUrl: string): FilmAbout | null {
  if (!raw || raw.type !== "standard") return null;
  const extract = str(raw.extract);
  if (!extract || extract.length < 160) return null;
  const page = str(raw.content_urls?.desktop?.page);
  const url = page && page.startsWith("https://en.wikipedia.org/wiki/") ? page : fallbackUrl;
  return { extract, url };
}

/* ── Award winners (pills on posters, dashboard rail) ───────────────── */

/**
 * The awards we badge, in priority order: a film that won several shows
 * the first. `badge` is the poster pill, short enough for a 106px card.
 */
export const AWARDS = {
  "best-picture": { qid: "Q102427", badge: "Best Picture", name: "Academy Award for Best Picture" },
  "palme-dor": { qid: "Q179808", badge: "Palme d'Or", name: "Cannes Palme d'Or" },
  "golden-lion": { qid: "Q209459", badge: "Golden Lion", name: "Venice Golden Lion" },
  "national-film-award": { qid: "Q1435633", badge: "National Award", name: "National Film Award for Best Feature Film" },
} as const;

export type AwardKey = keyof typeof AWARDS;

export const AWARD_KEYS = Object.keys(AWARDS) as AwardKey[];

export function isAwardKey(v: unknown): v is AwardKey {
  return typeof v === "string" && Object.prototype.hasOwnProperty.call(AWARDS, v);
}

/**
 * Winners of one award with a TMDB id. The join order is pinned (start
 * from the award's statements): left to the planner, a cold run of this
 * query took 25 s instead of under one.
 */
export function awardWinnersQuery(key: AwardKey): string {
  const award = AWARDS[key].qid;
  return `SELECT ?film ?tmdb (MIN(?t) AS ?time) WHERE {
  hint:Query hint:optimizer "None" .
  ?st ps:P166 wd:${award} .
  ?film p:P166 ?st .
  ?film wdt:P4947 ?tmdb .
  OPTIONAL { ?st pq:P585 ?t . }
} GROUP BY ?film ?tmdb LIMIT 300`;
}

export interface AwardWinner {
  tmdbId: number;
  /** Year of the ceremony or festival. */
  awardYear: number | null;
}

/** Newest first; winners without a date go last. One entry per TMDB id. */
export function readAwardWinners(answer: unknown): AwardWinner[] {
  const out = new Map<number, AwardWinner>();
  for (const r of bindings(answer) ?? []) {
    const raw = val(r, "tmdb");
    if (!raw || !/^[1-9]\d{0,9}$/.test(raw)) continue;
    const t = val(r, "time");
    const year = t && /^\d{4}/.test(t) ? Number(t.slice(0, 4)) : null;
    const tmdbId = Number(raw);
    const prev = out.get(tmdbId);
    if (!prev || (year != null && (prev.awardYear == null || year < prev.awardYear))) out.set(tmdbId, { tmdbId, awardYear: year });
  }
  return [...out.values()].sort((a, b) => (b.awardYear ?? -Infinity) - (a.awardYear ?? -Infinity));
}

/** TMDB id → the award to badge (highest priority) and its year. */
export type AwardIndex = Record<string, { award: AwardKey; year: number | null }>;

export interface AwardIndexResponse {
  index: AwardIndex;
}

export function buildAwardIndex(lists: Array<{ key: AwardKey; winners: AwardWinner[] }>): AwardIndex {
  const index: AwardIndex = {};
  for (const key of AWARD_KEYS) {
    const list = lists.find((l) => l.key === key);
    for (const w of list?.winners ?? []) {
      if (!index[w.tmdbId]) index[w.tmdbId] = { award: key, year: w.awardYear };
    }
  }
  return index;
}

/* ── Formatting ───────────────────────────────────────────────────────── */

/** Compact money in the viewer's locale: "$1.1B", "€45M". */
export function formatMoney(m: FilmMoney, locale?: string): string {
  try {
    return new Intl.NumberFormat(locale, { style: "currency", currency: m.currency, notation: "compact", maximumFractionDigits: 1 }).format(m.amount);
  } catch {
    return `${m.currency} ${Math.round(m.amount).toLocaleString()}`;
  }
}
