"use client";

import {
  languageLabel,
  recommendationId,
  type Recommendation,
  type RecommendationPreferences,
  type TrendingHeroResponse,
} from "@/lib/api";
import { cardReasons, whyForYou, type RailTheme, type TasteAnchor, type TasteSignals } from "@/lib/taste";

export interface StackLike {
  id: string;
  label: string;
  subtitle: string;
  movies: Recommendation[];
  byLanguage?: Record<string, Recommendation[]>;
}

/** How a rail draws its cards. The page alternates them so it has a rhythm
 *  instead of fifteen identical rows:
 *   - "ranked"  wide 16:9 cards with a rank numeral (the Top 10 only)
 *   - "wide"    16:9 backdrop cards, a size below the Top 10's
 *   - "feature" portrait posters a size up (the user's first language rail)
 *   - "poster"  the standard portrait rail
 *  Presentation only: which films a rail holds never depends on it. */
type ShelfVariant = "spotlight" | "ranked" | "wide" | "feature" | "poster";

export interface Shelf {
  id: string;
  /** Small-caps kicker shown above the title. Only where it adds a fact
   *  the title does not state. */
  eyebrow?: string;
  /** Quiet lead-in read as one line with the title: "Because you liked"
   *  + "Twin Peaks". Keeps the film name from reading as the rail's subject. */
  lead?: string;
  title: string;
  subtitle?: string;
  variant: ShelfVariant;
  /** Capped list rendered in the rail. */
  movies: Recommendation[];
  /** Uncapped source list — the See-all overlay expands to THIS, so a
   *  "Top 20 shown" rail still opens a 50-deep collection. */
  fullMovies?: Recommendation[];
  /** When true, hides the "See all" action button (e.g. strict Top 10 rows). */
  hideSeeAll?: boolean;
}

/** Graceful floor: rails stay alive as items are rated, avoiding abrupt collapse */
const MIN_SHELF = 2;

/** Visible card cap for identity rails (language / Hollywood / World cinema). */
const IDENTITY_VISIBLE = 24;
/** Visible card cap for theme rails (fresh / genre / gems / classics). */
const THEME_VISIBLE = 20;
/** Extra items consumed per identity rail that only surface in the See-all
 *  overlay — deepens collections without crowding other rails' source pool. */
const OVERLAY_RESERVE = 12;

/** Genres banned from *curated* surfaces (spotlight / Top-10 / fresh).
 *  Concert films and docs dominate IMDb ratings (Hans Zimmer: Live in Prague
 *  outranks narrative cinema by construction), which instantly makes
 *  "your top matches" feel wrong. They stay available in their own rails. */
const NON_NARRATIVE_GENRES = new Set(["Music", "Documentary"]);

function isNarrative(m: Recommendation): boolean {
  return !NON_NARRATIVE_GENRES.has(m.primary_genre ?? "");
}

const CURRENT_YEAR = new Date().getFullYear();

function yearOf(m: Recommendation): number {
  const y = typeof m.year === "number" ? m.year : parseInt(String(m.year ?? ""), 10);
  return Number.isFinite(y) ? y : 0;
}

/** IMDb-only quality signal, as everywhere else in the app: a title IMDb
 *  has no rating for is unverified (0), never backfilled from TMDB's
 *  vote_average / vote_count. */
function ratingOf(m: Recommendation): number {
  return m.imdb_rating ?? 0;
}

function votesOf(m: Recommendation): number {
  return m.imdb_votes ?? 0;
}

/** IMDb rating pulled towards 6.5 by a 1,000-vote prior: a rating backed
 *  by few votes counts for less (9.0 from 100 votes ≈ 6.7; 7.8 from 20,000
 *  ≈ 7.7). The prior is small so regional films, whose vote counts run far
 *  below Hollywood's, are not flattened. */
function shrunkRating(m: Recommendation): number {
  const r = ratingOf(m);
  if (r <= 0) return 0;
  const v = votesOf(m);
  return (v * r + 1000 * 6.5) / (v + 1000);
}

/** Prominence: quality × cultural footprint (log of the vote count), so
 *  widely seen hits lead a stack over niche high-rated films. */
function prominenceScore(m: Recommendation): number {
  return shrunkRating(m) * Math.log10(Math.max(votesOf(m), 10));
}

/** Interleaves an array of arrays round-robin deterministically. */
function interleaveRoundRobin<T>(arrays: T[][]): T[] {
  const cursors = arrays.map(() => 0);
  const result: T[] = [];
  let added = true;
  while (added) {
    added = false;
    for (let i = 0; i < arrays.length; i++) {
      if (cursors[i] < arrays[i].length) {
        result.push(arrays[i][cursors[i]++]);
        added = true;
      }
    }
  }
  return result;
}

/** Personal fit in [0,1]: the percentile of the model's fused score within
 *  the bucket a movie came from. Scores are min-max normalised per bucket on
 *  the backend, so only within-bucket ranks are meaningful. Movies from
 *  payloads without scores (old caches, pre-score backend) get no entry and
 *  every consumer falls back to prominence-only ordering. */
type FitMap = Map<number, number>;

function computePersonalFit(buckets: Recommendation[][]): FitMap {
  const fit: FitMap = new Map();
  for (const bucket of buckets) {
    const scored = bucket.filter((m) => typeof m.score === "number" && Number.isFinite(m.score));
    if (scored.length < 3) continue;
    const sorted = [...scored].sort((a, b) => (b.score as number) - (a.score as number));
    sorted.forEach((m, i) => {
      const id = recommendationId(m);
      if (!fit.has(id)) fit.set(id, 1 - i / (sorted.length - 1));
    });
  }
  return fit;
}

/** How many cards at the head of a rail are drawn from its hit films. */
const HIT_LEAD = 15;

/** Weight of personal fit vs. acclaim when ordering a rail's hit lead. */
const LEAD_FIT_WEIGHT = 0.65;

/** Order a single-language pool for the lead: the candidate set is still the
 *  pool's most prominent titles (2× the lead size — the "hits first"
 *  contract), but within it the order follows personal fit blended with
 *  acclaim, so every user doesn't open on the same blockbusters. */
function leadOrder(arr: Recommendation[], count: number, fit?: FitMap): Recommendation[] {
  const byProm = [...arr].sort((a, b) => prominenceScore(b) - prominenceScore(a));
  if (!fit || fit.size === 0 || !byProm.some((m) => fit.has(recommendationId(m)))) return byProm;
  const hitPool = byProm.slice(0, Math.max(count * 2, 24));
  const n = hitPool.length;
  const key = new Map<Recommendation, number>();
  hitPool.forEach((m, i) => {
    const promPct = n > 1 ? 1 - i / (n - 1) : 1;
    const f = fit.get(recommendationId(m)) ?? 0.5; // unscored: neutral
    key.set(m, LEAD_FIT_WEIGHT * f + (1 - LEAD_FIT_WEIGHT) * promPct);
  });
  hitPool.sort((a, b) => (key.get(b) ?? 0) - (key.get(a) ?? 0));
  return [...hitPool, ...byProm.slice(n)];
}

/** Ensures that the first `count` movies in any rail are drawn from the
 *  pool's hit films, ordered by personal fit × acclaim (see `leadOrder`),
 *  with deeper catalog items trailing.
 *  When multiple languages are present, top hits are round-robin interleaved across
 *  all represented languages so no single language (e.g. English) monopolizes the head,
 *  and the tail continues alternating so items are never chunked into solid language blocks. */
function ensureHitLead(movies: Recommendation[], count = 15, fit?: FitMap): Recommendation[] {
  if (!movies || movies.length === 0) return [];
  if (movies.length <= 1) return [...movies];

  const byLang = new Map<string, Recommendation[]>();
  for (const m of movies) {
    const lg = m.original_language || "unknown";
    if (!byLang.has(lg)) byLang.set(lg, []);
    byLang.get(lg)!.push(m);
  }

  // Single-language pool
  if (byLang.size <= 1) {
    const sorted = leadOrder(movies, count, fit);
    const leadHits = sorted.slice(0, count);
    const leadHitIds = new Set(leadHits.map((m) => recommendationId(m)));
    const remaining = movies.filter((m) => !leadHitIds.has(recommendationId(m)));
    return [...leadHits, ...remaining];
  }

  // Multi-language pool: order hits within each language, then round-robin
  // interleave so each language's blockbusters lead fairly together
  const sortedByLang: Recommendation[][] = [];
  for (const [, arr] of byLang) {
    sortedByLang.push(leadOrder(arr, count, fit));
  }

  const interleaved = interleaveRoundRobin(sortedByLang);
  const leadHits = interleaved.slice(0, count);
  const remaining = interleaved.slice(count);
  return [...leadHits, ...remaining];
}

function dedupe(movies: Recommendation[]): Recommendation[] {
  const seen = new Set<number>();
  const out: Recommendation[] = [];
  for (const m of movies) {
    const id = recommendationId(m);
    if (seen.has(id)) continue;
    seen.add(id);
    out.push(m);
  }
  return out;
}

const GENRE_SHELF_TITLES: Record<string, string> = {
  "Action": "Action & Adrenaline",
  "Adventure": "Epic Adventures",
  "Animation": "Animated Wonders",
  "Comedy": "Comedies That Land",
  "Crime": "Crime & Consequence",
  "Documentary": "True Stories",
  "Drama": "Powerful Dramas",
  "Family": "Family Movie Night",
  "Fantasy": "Realms of Fantasy",
  "History": "Pages of History",
  "Horror": "Lights Off, Horror On",
  "Music": "Stories in Song",
  "Mystery": "Whodunits & Twists",
  "Romance": "For the Romantics",
  "Science Fiction": "Beyond the Stars",
  "Thriller": "Edge-of-Seat Thrillers",
  "War": "Frontlines",
  "Western": "Outlaws & Open Plains",
};

export interface AnchorRailInput {
  anchor: TasteAnchor;
  movies: Recommendation[];
}

export interface CrossLanguageRailInput {
  anchor: TasteAnchor;
  byLanguage: Record<string, Recommendation[]>;
}

/** "Telugu", "Telugu & Tamil", "Telugu, Tamil & Malayalam". */
function joinLabels(labels: string[]): string {
  return labels.length <= 1 ? labels.join("") : `${labels.slice(0, -1).join(", ")} & ${labels[labels.length - 1]}`;
}

export function buildShelves(
  stacks: StackLike[],
  preferences: RecommendationPreferences,
  trendingHero?: TrendingHeroResponse | null,
  seenIds?: Set<number>,
  anchorRails: AnchorRailInput[] = [],
  taste: TasteSignals | null = null,
  crossLanguage: CrossLanguageRailInput | null = null
): { heroMovies: Recommendation[]; shelves: Shelf[] } {
  const byId = new Map<string, StackLike>();
  for (const s of stacks) byId.set(s.id, s);

  const matched = byId.get("matched");
  const hollywood = byId.get("hollywood");
  const world = byId.get("other");

  // ── Preferred Languages Pool ──────────────────────────────────────────────
  // At least 70% (7 out of 10) of all dashboard stacks MUST draw only from the
  // languages chosen in user preferences. Only the World-cinema rail sources
  // outside this pool (and Hollywood joins it iff English was selected).
  const selectedLanguages = (preferences.languages || []).filter(Boolean);
  const hasEn = selectedLanguages.includes("en") || selectedLanguages.length === 0;

  // Gather language arrays across matched regional cinema and Hollywood,
  // then interleave them round-robin so the base preferred pool is organically
  // distributed across all user-selected languages from the root.
  const preferredLangBuckets: Recommendation[][] = [];
  if (matched?.byLanguage && Object.keys(matched.byLanguage).length > 0) {
    for (const [lg, arr] of Object.entries(matched.byLanguage)) {
      if (lg !== "_merged" && arr && arr.length > 0) {
        preferredLangBuckets.push(arr);
      }
    }
  } else if (matched?.movies && matched.movies.length > 0) {
    preferredLangBuckets.push(matched.movies);
  }
  if (hasEn && hollywood?.movies && hollywood.movies.length > 0) {
    preferredLangBuckets.push(hollywood.movies);
  }

  const preferredPool = dedupe(
    preferredLangBuckets.length > 1
      ? interleaveRoundRobin(preferredLangBuckets)
      : (preferredLangBuckets[0] ?? [])
  );

  const discoveryPool = dedupe(world?.movies ?? []);

  // Personal fit per source bucket (each regional language, Hollywood, World).
  const personalFit = computePersonalFit([
    ...Object.entries(matched?.byLanguage ?? {})
      .filter(([lg]) => lg !== "_merged")
      .map(([, arr]) => arr ?? []),
    ...(matched?.byLanguage && Object.keys(matched.byLanguage).length > 0 ? [] : [matched?.movies ?? []]),
    hollywood?.movies ?? [],
    world?.movies ?? [],
  ]);

  // Fallback to broader master pool only if preferred pool is empty
  const basePool = preferredPool.length >= MIN_SHELF ? preferredPool : dedupe([...preferredPool, ...discoveryPool]);

  const narrativePool = basePool.filter(isNarrative);
  const curatedSource = narrativePool.length >= MIN_SHELF ? narrativePool : basePool;

  const shelves: Shelf[] = [];

  // ── Disjoint allocation core ─────────────────────────────────────────────
  // Every movie consumed by ANY rail (visible cards AND See-all overlay
  // reserves) is marked used globally, so a title can never appear on two
  // stacks. Rails unable to field at least MIN_SHELF unused items are skipped
  // outright — sparse "5 movies" rails are structurally impossible now.
  const usedIds = new Set<number>(seenIds ? Array.from(seenIds).map(Number) : []);
  const takeFrom = (
    pool: Recommendation[],
    visibleCap: number,
    opts: {
      minNeeded?: number;
      reserve?: number;
      seed?: string;
      skipHitLead?: boolean;
      /** Re-order the hit lead (the first 15) without changing which titles are in it. */
      leadSort?: (a: Recommendation, b: Recommendation) => number;
    } = {}
  ): { movies: Recommendation[]; fullMovies?: Recommendation[] } | null => {
    const unused = dedupe(pool.filter((m) => !usedIds.has(recommendationId(m))));
    const minNeeded = opts.minNeeded ?? Math.min(visibleCap, MIN_SHELF);
    if (unused.length < minNeeded) return null;
    // Task contract: each stack's first 15 films are hit films. The backend
    // serves buckets hit-led already; re-assert here because category
    // filters (fresh-year sort, genre membership, gems window) reorder the
    // pool after it left the server.
    const ordered = opts.skipHitLead ? unused : ensureHitLead(unused, HIT_LEAD, personalFit);
    if (opts.leadSort && !opts.skipHitLead) {
      // Array.prototype.sort is stable: ties keep the fit × acclaim order.
      ordered.splice(0, HIT_LEAD, ...ordered.slice(0, HIT_LEAD).sort(opts.leadSort));
    }
    const movies = ordered.slice(0, visibleCap);
    const reserveCount = opts.reserve ?? 0;
    const deep = ordered.slice(visibleCap);

    // ── Exploration slot (epsilon-greedy style) ──
    // Theme rails (seed provided) sacrifice ONE mid-rail slot — never slots
    // 1–3, which stay strictly hit-led for user trust — to a high-variance
    // long-tail candidate: decent rating but thin vote mass, i.e. genuinely
    // uncertain reception the scorer can't rank confidently. Deterministic
    // pick seeded by shelf id + ids (no per-render shuffle).
    if (opts.seed && movies.length >= MIN_SHELF && deep.length > 0) {
      // High-variance but NOT junk: real TMDB audience footprint required —
      // zero-footprint micro-releases are the "nobody knows this" class.
      const explorables = deep.filter(
        (m) =>
          (votesOf(m) >= 2000 && votesOf(m) <= 25_000) &&
          ratingOf(m) >= 7.0 &&
          (m.popularity ?? 0) >= 1.0
      );
      if (explorables.length > 0) {
        const seedStr =
          opts.seed + "|" + explorables.map((m) => recommendationId(m)).join(",");
        let h = 0;
        for (let i = 0; i < seedStr.length; i++) {
          h = (h * 31 + seedStr.charCodeAt(i)) >>> 0;
        }
        const wild = explorables[h % explorables.length];
        if (!movies.some((m) => recommendationId(m) === recommendationId(wild))) {
          const pos = Math.min(12, movies.length - 1);
          movies[pos] = wild;
        }
      }
    }

    // The See-all list starts with exactly what the rail shows (the
    // exploration pick included), then continues into the reserve. Every
    // title in either list is marked used: the exploration pick comes from
    // beyond the reserve, and used to stay available to later rails, where
    // it could appear a second time.
    const fullMovies =
      reserveCount > 0 && ordered.length > visibleCap
        ? dedupe([...movies, ...ordered.slice(0, visibleCap + reserveCount)])
        : undefined;
    for (const m of movies) usedIds.add(recommendationId(m));
    for (const m of fullMovies ?? []) usedIds.add(recommendationId(m));
    return { movies, fullMovies };
  };

  /* ── Critically Acclaimed ranking — feeds the hero billboard + Top-10 rail.
     Cross-language pools are ranked by PER-LANGUAGE percentile prominence:
     raw vote counts skew anglophone, so a 40k-vote Telugu blockbuster should
     outrank an 80k-vote Hollywood title inside a mixed stack. (The hero
     intentionally mirrors the Top-10 head; it is the billboard for that rail,
     not an extra stack.) ── */
  const langPercentile = new Map<number, number>();
  {
    const byLang = new Map<string, Recommendation[]>();
    for (const m of curatedSource) {
      const lg = m.original_language ?? "";
      if (!byLang.has(lg)) byLang.set(lg, []);
      byLang.get(lg)!.push(m);
    }
    for (const [, arr] of byLang) {
      const sorted = [...arr].sort((a, b) => prominenceScore(a) - prominenceScore(b));
      sorted.forEach((m, i) =>
        langPercentile.set(recommendationId(m), arr.length > 1 ? i / (sorted.length - 1) : 0.5)
      );
    }
  }
  const normProminence = (m: Recommendation): number =>
    langPercentile.get(recommendationId(m)) ?? 0;

  // "Your Top 10 Matches" must actually be matches: rank by the model's
  // personal fit blended with per-language acclaim (the 7.0 floor below still
  // guarantees quality). Without scores this is acclaim-only, as before.
  const hasFit = personalFit.size > 0;
  const matchRank = (m: Recommendation): number => {
    if (!hasFit) return normProminence(m);
    const f = personalFit.get(recommendationId(m)) ?? 0.5;
    return 0.6 * f + 0.4 * normProminence(m);
  };

  // With fit in play, also require the top half of per-language acclaim so a
  // niche high-scoring title can't take a "Top 10" slot from known films.
  const acclaimedCandidates = [...curatedSource]
    .filter(
      (m) =>
        !usedIds.has(Number(recommendationId(m))) &&
        ratingOf(m) >= 7.0 &&
        (!hasFit || normProminence(m) >= 0.5)
    )
    .sort((a, b) => matchRank(b) - matchRank(a));
  const baseAcclaimed =
    acclaimedCandidates.length >= 10
      ? acclaimedCandidates
      : [...curatedSource]
        .filter((m) => !usedIds.has(Number(recommendationId(m))))
        .sort((a, b) => matchRank(b) - matchRank(a));

  // Multi-language fair allocation: group acclaimed candidates by language
  // and round-robin interleave so every user-selected language gets fair, alternating
  // representation in the Top 10 matches instead of being monopolized by one language.
  const acclaimedByLang = new Map<string, Recommendation[]>();
  for (const m of baseAcclaimed) {
    const lg = m.original_language ?? "unknown";
    if (!acclaimedByLang.has(lg)) acclaimedByLang.set(lg, []);
    acclaimedByLang.get(lg)!.push(m);
  }
  const acclaimedPool = acclaimedByLang.size > 1
    ? interleaveRoundRobin([...acclaimedByLang.values()])
    : baseAcclaimed;

  /* ── Hero billboard ──────────────────────────
     When TMDB trending data is available, the hero interleaves trending/recent
     OTT movies with personal recommendation picks (3 trending + 2 personal).
     The epoch-seeded shuffle rotates the selection every 12 hours so returning
     users see fresh content. Falls back to the original acclaimed-pool hero
     when trending data is unavailable. ── */
  let heroMovies: Recommendation[];

  const trendingCandidates = (trendingHero?.results ?? []).filter(
    (m) => !usedIds.has(Number(recommendationId(m)))
  );
  const trendingEpoch = trendingHero?.epoch ?? 0;

  if (trendingCandidates.length >= 3) {
    // Epoch-seeded deterministic shuffle — stable within a 12h window,
    // changes every rotation without requiring localStorage or extra state.
    const epochShuffle = <T>(arr: T[], seed: number): T[] => {
      const out = [...arr];
      let h = seed;
      for (let i = out.length - 1; i > 0; i--) {
        h = ((h * 1103515245 + 12345) >>> 0);
        const j = h % (i + 1);
        [out[i], out[j]] = [out[j], out[i]];
      }
      return out;
    };

    // Dedupe trending against the user's recommendation pool to avoid repeats
    const recsIds = new Set(curatedSource.map((m) => Number(recommendationId(m))));
    const uniqueTrending = trendingCandidates.filter(
      (m) => !recsIds.has(Number(recommendationId(m)))
    );

    // If too few unique trending remain after dedup, fall back to all trending
    const trendPool = uniqueTrending.length >= 3 ? uniqueTrending : trendingCandidates;

    // Shuffle with epoch seed and take top 3
    const shuffled = epochShuffle(trendPool, trendingEpoch);
    const trendingPicks = shuffled
      .slice(0, 2)
      .map((m) => ({ ...m, kicker: "Trending now" }));

    // 3 personal picks, rotated every 12h through the user's top 9 matches
    // (all strong picks), so returning users see a fresh billboard while the
    // first slide stays made for them.
    const trendingIds = new Set(trendingPicks.map((m) => Number(recommendationId(m))));
    const personalPicks = epochShuffle(
      acclaimedPool.filter((m) => !trendingIds.has(Number(recommendationId(m)))).slice(0, 9),
      trendingEpoch + 1
    ).slice(0, 3);

    // Interleave personal, trending, personal, trending, … — the first
    // billboard (the LCP and the first impression) is always made for this
    // user; trending slots keep the rotation feeling current.
    heroMovies = [];
    let ti = 0, pi = 0;
    for (let slot = 0; slot < 5; slot++) {
      if (slot % 2 === 1 && ti < trendingPicks.length) {
        heroMovies.push(trendingPicks[ti++]);
      } else if (pi < personalPicks.length) {
        heroMovies.push(personalPicks[pi++]);
      } else if (ti < trendingPicks.length) {
        heroMovies.push(trendingPicks[ti++]);
      } else if (pi < personalPicks.length) {
        heroMovies.push(personalPicks[pi++]);
      }
    }
  } else {
    // Fallback: original acclaimed-pool hero (no trending data available)
    heroMovies = acclaimedPool.slice(0, 5);

    // Guarantee the billboard features at least one CURRENT-YEAR release —
    // a wall of back-catalogue classics makes the product feel stale.
    if (!heroMovies.some((m) => yearOf(m) === CURRENT_YEAR)) {
      const freshYearBest = [...curatedSource]
        .filter((m) => !usedIds.has(Number(recommendationId(m))) && yearOf(m) === CURRENT_YEAR)
        .sort((a, b) => normProminence(b) - normProminence(a))[0];
      if (freshYearBest) {
        heroMovies.splice(Math.min(2, heroMovies.length), 0, freshYearBest);
        if (heroMovies.length > 5) heroMovies.length = 5;
      } else {
        const maxYear = Math.max(...curatedSource.map(yearOf), 0);
        const newest = [...curatedSource]
          .filter((m) => !usedIds.has(Number(recommendationId(m))) && yearOf(m) === maxYear)
          .sort((a, b) => normProminence(b) - normProminence(a))[0];
        if (newest) heroMovies.splice(Math.min(2, heroMovies.length), 0, newest);
      }
    }
  }

  // Ensure heroMovies strictly contains no seen / rated movies
  heroMovies = heroMovies.filter((m) => !usedIds.has(Number(recommendationId(m))));

  // If rated movies were removed, backfill fresh items from acclaimedPool so hero has up to 5 cards
  if (heroMovies.length < 5) {
    const existingHeroIds = new Set(heroMovies.map((m) => Number(recommendationId(m))));
    const fillCandidates = acclaimedPool.filter(
      (m) => !usedIds.has(Number(recommendationId(m))) && !existingHeroIds.has(Number(recommendationId(m)))
    );
    for (const m of fillCandidates) {
      if (heroMovies.length >= 5) break;
      heroMovies.push(m);
      existingHeroIds.add(Number(recommendationId(m)));
    }
  }
  // Billboard copy: a kicker and one true sentence on why it's here. The
  // backend's `reason` is model jargon ("genre overlap • strong collaborative
  // match"), so it is replaced with taste-derived copy.
  heroMovies = heroMovies.map((m, i) => ({
    ...m,
    kicker: m.kicker ?? (i === 0 ? "Top pick for you" : "Picked for you"),
    reason: whyForYou(m, taste),
  }));

  // Mark all hero movies as used so they never duplicate on the rails below
  for (const m of heroMovies) {
    usedIds.add(Number(recommendationId(m)));
  }

  /* ── 1 · Ranked Top 10 — highest-prominence matches across all selected languages ── */
  const top10 = takeFrom(acclaimedPool, 10, { minNeeded: 5, skipHitLead: true });
  if (top10) {
    shelves.push({
      id: "acclaimed",
      title: "Your Top 10 Matches",
      variant: "ranked",
      movies: top10.movies,
      hideSeeAll: true,
    });
  }

  /* ── 1a · "Because you liked {title}" — anchored on the user's own recent
     loves (or a title rated up this visit). The strongest personalization
     signal a rail can carry, and it visibly changes when the user acts. ── */
  anchorRails.forEach((rail, i) => {
    const taken = takeFrom(rail.movies, THEME_VISIBLE, {
      seed: `anchor-${rail.anchor.tmdbId}`,
      minNeeded: 6,
      skipHitLead: true, // similarity order IS the point of this rail
    });
    if (!taken) return;
    shelves.push({
      id: `because-${i}`,
      lead: "Because you liked",
      title: rail.anchor.title,
      variant: "poster",
      movies: taken.movies,
      // "See all" would back-fill with generic picks unrelated to the anchor.
      hideSeeAll: true,
    });
  });

  /* ── 1a′ · One loved title, matched in the user's other languages ──
     The recommender's multilingual embeddings at work: Parasite → its
     closest Telugu, Tamil and Malayalam films. Languages alternate so none
     takes the whole row; each language's best match says so. */
  if (crossLanguage) {
    const perLang = Object.entries(crossLanguage.byLanguage)
      .map(([lang, arr]) => ({ lang, movies: arr.filter((m) => !usedIds.has(recommendationId(m))) }))
      .filter((l) => l.movies.length > 0);
    const firstOfLang = new Set(perLang.map((l) => recommendationId(l.movies[0])));
    const labelled = interleaveRoundRobin(perLang.map((l) => l.movies)).map((m) =>
      firstOfLang.has(recommendationId(m))
        ? { ...m, cardReason: `Closest ${languageLabel(m.original_language ?? "")} match` }
        : m
    );
    const taken = takeFrom(labelled, THEME_VISIBLE, { minNeeded: 6, skipHitLead: true });
    if (taken) {
      const shown = [...new Set(taken.movies.map((m) => (m.original_language ?? "").toLowerCase()))].filter(Boolean);
      shelves.push({
        id: "crosslang",
        eyebrow: `Closest matches in ${joinLabels(shown.map(languageLabel))}`,
        lead: "If you loved",
        title: crossLanguage.anchor.title,
        variant: "poster",
        movies: taken.movies,
        hideSeeAll: true,
      });
    }
  }

  /* ── 1b · Dynamic "From the Vision of [Director]" mini-shelf ──
     Appears only when one creator dominates the user's preferred pool with
     ≥3 well-rated films — an auteur signature worth its own rail. */
  {
    const dirFilms = new Map<string, Recommendation[]>();
    for (const m of curatedSource) {
      const d = (m.director ?? "").trim();
      if (!d || d.toLowerCase() === "unknown") continue;
      if ((ratingOf(m) ?? 0) < 6.5) continue;
      if (!dirFilms.has(d)) dirFilms.set(d, []);
      dirFilms.get(d)!.push(m);
    }
    const topDirector = [...dirFilms.entries()]
      .filter(([, arr]) => arr.length >= 4)
      .sort((a, b) => b[1].length - a[1].length)[0];
    if (topDirector) {
      const [name, films] = topDirector;
      // A single director's filmography is naturally small — override the
      // generic 15-card floor so auteur rails can exist at all.
      const taken = takeFrom(
        [...films].sort((a, b) => ratingOf(b) - ratingOf(a)),
        Math.min(THEME_VISIBLE, films.length),
        { seed: `director-${name}`, minNeeded: 3 }
      );
      if (taken) {
        shelves.push({
          id: "director",
          title: `From the Vision of ${name.replace(/\b\w+/g, (w) => w[0].toUpperCase() + w.slice(1))}`,
          variant: "wide",
          movies: taken.movies,
          fullMovies: taken.movies,
        });
      }
    }
  }




  /* ── 2 · Dedicated language rails — one per preferred regional language ── */
  interface RegionalRail { key: string; label: string; pool: Recommendation[] }
  const regionalByLang = matched?.byLanguage ?? {};
  const regionalRails: RegionalRail[] = Object.entries(regionalByLang)
    .filter(([lang]) => lang !== "_merged")
    .map(([lang, arr]) => ({ key: lang, label: `${languageLabel(lang)} Blockbusters & Hits`, pool: dedupe(arr ?? []) }))
    .filter(({ pool }) => pool.length >= MIN_SHELF);
  if (regionalRails.length === 0 && (matched?.movies.length ?? 0) >= MIN_SHELF) {
    regionalRails.push({
      key: "matched",
      label: matched!.label || "Regional Favorites",
      pool: dedupe(matched!.movies),
    });
  }
  let featured = false;
  for (const rail of regionalRails) {
    const taken = takeFrom(rail.pool, IDENTITY_VISIBLE, { reserve: OVERLAY_RESERVE });
    if (!taken) continue;
    // The first language rail is the user's home ground: one size up.
    const variant: ShelfVariant = featured ? "poster" : "feature";
    featured = true;
    shelves.push({
      id: rail.key === "matched" ? "matched" : `matched-${rail.key}`,
      title: rail.label,
      variant,
      movies: taken.movies,
      fullMovies: taken.fullMovies ?? taken.movies,
    });
  }

  /* ── 3 · Hollywood identity rail (only when English is selected/fallback) ── */
  if (hasEn) {
    const taken = takeFrom(hollywood?.movies ?? [], IDENTITY_VISIBLE, { reserve: OVERLAY_RESERVE });
    if (taken) {
      shelves.push({
        id: "hollywood",
        title: "Hollywood, Your Way",
        // English-only profiles have no regional rail to feature.
        variant: featured ? "poster" : "feature",
        movies: taken.movies,
        fullMovies: taken.fullMovies ?? taken.movies,
      });
    }
  }

  /* ── 4 · Fresh releases (strictly preferred languages) ── */
  // Newest first, then trending acceleration (backend velocity), then hits.
  const sortByYearThenHits = (arr: Recommendation[]) =>
    [...arr].sort((a, b) =>
      (yearOf(b) - yearOf(a)) ||
      ((b.trend_score ?? 0) - (a.trend_score ?? 0)) ||
      (prominenceScore(b) - prominenceScore(a))
    );

  // Check how many unused candidates exist before taking, widening the year window
  // progressively if the pool has fewer than 15 fresh titles.
  let freshCandidates = sortByYearThenHits(curatedSource.filter((m) => yearOf(m) >= CURRENT_YEAR - 3));
  let freshUnusedCount = freshCandidates.filter((m) => !usedIds.has(Number(recommendationId(m)))).length;

  if (freshUnusedCount < 15) {
    freshCandidates = sortByYearThenHits(curatedSource.filter((m) => yearOf(m) >= CURRENT_YEAR - 5));
    freshUnusedCount = freshCandidates.filter((m) => !usedIds.has(Number(recommendationId(m)))).length;
  }
  if (freshUnusedCount < 15) {
    freshCandidates = sortByYearThenHits(curatedSource.filter((m) => yearOf(m) >= CURRENT_YEAR - 8));
  }

  const freshTaken = takeFrom(
    freshCandidates,
    THEME_VISIBLE,
    // The lead is still the window's hits, but shown newest first: the hit
    // ordering alone put three-year-old blockbusters ahead of this year's
    // releases in a rail called "Fresh".
    { seed: "fresh", minNeeded: 10, reserve: OVERLAY_RESERVE, leadSort: (a, b) => yearOf(b) - yearOf(a) }
  );
  if (freshTaken) {
    shelves.push({
      id: "fresh",
      eyebrow: "Just landed",
      title: "Fresh & Buzzing",
      variant: "wide",
      movies: freshTaken.movies,
      fullMovies: freshTaken.fullMovies ?? freshTaken.movies,
    });
  }

  /* ── 5–7 · Genre micro-shelves (strictly preferred languages) ── */
  const genreCounts = new Map<string, number>();
  for (const m of curatedSource) {
    if (usedIds.has(Number(recommendationId(m)))) continue;
    const genres = m.genres?.length ? m.genres : m.primary_genre ? [m.primary_genre] : [];
    for (const g of genres) {
      if (g && g !== "Unknown" && !NON_NARRATIVE_GENRES.has(g)) {
        genreCounts.set(g, (genreCounts.get(g) ?? 0) + 1);
      }
    }
  }

  // Which three genres get a rail. Pool frequency alone picks the same
  // ones for everybody (most films are tagged Drama), so genres the user
  // has actually rated up come first, in their order of preference; pool
  // frequency fills what is left. A genre still needs 10 unused titles.
  const viableGenres = [...genreCounts.entries()].filter(([, count]) => count >= 10);
  // A genre the user keeps turning down goes last: it gets a rail only when
  // fewer than three others are viable, so the page never loses a rail.
  const lovedRank = new Map((taste?.topGenres ?? []).map((g, i) => [g, i] as const));
  const avoided = new Set(taste?.avoidGenres ?? []);
  const genreRank = (g: string) => (avoided.has(g) ? Infinity : lovedRank.get(g) ?? Number.MAX_SAFE_INTEGER);
  const topGenres = viableGenres
    .sort((a, b) => {
      const ra = genreRank(a[0]), rb = genreRank(b[0]);
      return (ra === rb ? 0 : ra < rb ? -1 : 1) || b[1] - a[1];
    })
    .slice(0, 3)
    .map(([g]) => g);

  topGenres.forEach((genre, i) => {
    const membersFull = curatedSource.filter((m) => {
      const gs = m.genres?.length ? m.genres : [m.primary_genre ?? ""];
      return gs.includes(genre);
    });
    const taken = takeFrom(membersFull, THEME_VISIBLE, {
      seed: `genre-${i}-${genre}`,
      minNeeded: 10,
      reserve: OVERLAY_RESERVE,
    });
    if (!taken) return;
    shelves.push({
      id: `genre-${i}`,
      // Only claim it when the user's own ratings say so.
      eyebrow: lovedRank.has(genre) ? "Because you're into it" : undefined,
      title: GENRE_SHELF_TITLES[genre] ?? `${genre} Spotlight`,
      variant: "poster",
      movies: taken.movies,
      fullMovies: taken.fullMovies ?? taken.movies,
    });
  });

  /* ── 8 · Hidden gems (strictly preferred languages) ──
     Ordered by the vote-shrunk IMDb rating blended with personal fit, and
     kept in that order. The generic hit lead sorts by rating × log(votes),
     which put the most-voted (least hidden) titles of the window first;
     a raw rating sort instead rewards a 9.1 from 120 votes. Shrinking
     towards 6.5 with a 1,000-vote prior discounts exactly those. */
  const gemScore = (m: Recommendation): number => {
    const quality = Math.min(1, Math.max(0, (shrunkRating(m) - 6) / 2.5));
    const f = personalFit.get(recommendationId(m));
    return f === undefined ? quality : 0.5 * quality + 0.5 * f;
  };
  const byGemScore = (a: Recommendation, b: Recommendation) => gemScore(b) - gemScore(a);
  let gemsCandidates = curatedSource
    .filter((m) => {
      const v = votesOf(m);
      return v >= 100 && v <= 45_000 && ratingOf(m) >= 6.8;
    })
    .sort(byGemScore);

  const gemsUnusedCount = gemsCandidates.filter((m) => !usedIds.has(Number(recommendationId(m)))).length;
  if (gemsUnusedCount < 12) {
    gemsCandidates = curatedSource
      .filter((m) => votesOf(m) <= 90_000 && ratingOf(m) >= 6.7)
      .sort(byGemScore);
  }

  const gemsTaken = takeFrom(gemsCandidates, THEME_VISIBLE, {
    seed: "gems",
    skipHitLead: true,
    minNeeded: 10,
    reserve: OVERLAY_RESERVE,
  });
  if (gemsTaken) {
    shelves.push({
      id: "gems",
      title: "Hidden Gems",
      variant: "poster",
      movies: gemsTaken.movies,
      fullMovies: gemsTaken.fullMovies ?? gemsTaken.movies,
    });
  }

  /* ── 9 · Classics (opt-in, strictly preferred languages) ── */
  if (preferences.include_classics) {
    const classicsTaken = takeFrom(
      curatedSource
        .filter((m) => yearOf(m) > 0 && yearOf(m) < 2000)
        .sort((a, b) => ratingOf(b) - ratingOf(a)),
      THEME_VISIBLE,
      { seed: "classics", minNeeded: 10, reserve: OVERLAY_RESERVE }
    );
    if (classicsTaken) {
      shelves.push({
        id: "classics",
        eyebrow: "Before 2000",
        title: "Timeless Classics",
        variant: "poster",
        movies: classicsTaken.movies,
        fullMovies: classicsTaken.fullMovies ?? classicsTaken.movies,
      });
    }
  }

  /* ── 10 · World cinema identity rail (the ONE cross-cultural stack) ── */
  const worldTaken = takeFrom(discoveryPool, IDENTITY_VISIBLE, { reserve: OVERLAY_RESERVE });
  if (worldTaken) {
    shelves.push({
      id: "world",
      eyebrow: "Across cultures",
      title: "World Cinema Gems",
      variant: "wide",
      movies: worldTaken.movies,
      fullMovies: worldTaken.fullMovies ?? worldTaken.movies,
    });
  }

  // One-line reasons under the posters of every recommender rail. The theme
  // keeps a card from repeating what its rail header already says.
  const themes: Record<string, RailTheme> = { fresh: { fresh: true }, gems: { gems: true }, hollywood: { language: "en" } };
  topGenres.forEach((genre, i) => { themes[`genre-${i}`] = { genre }; });
  for (const rail of regionalRails) themes[rail.key === "matched" ? "matched" : `matched-${rail.key}`] = { language: rail.key };
  // The cross-language rail labels its own cards (the language match).
  const annotated = shelves.map((shelf) => shelf.id === "crosslang" ? shelf : ({
    ...shelf,
    movies: cardReasons(shelf.movies, taste, themes[shelf.id]),
    fullMovies: shelf.fullMovies && cardReasons(shelf.fullMovies, taste, themes[shelf.id]),
  }));

  const railGenres = Object.fromEntries(topGenres.map((genre, i) => [`genre-${i}`, genre] as const));
  return { heroMovies, shelves: orderRailsForUser(annotated, taste, railGenres) };
}

/** Fewest loved/liked titles before rails move: below this the shares are
 *  one or two films wide. */
const RAIL_ORDER_MIN_POSITIVES = 5;
/** Most slots one rail can climb. Small on purpose: the order is a nudge
 *  towards what the user rates up, not a reshuffle of the page. */
const RAIL_ORDER_MAX_CLIMB = 3;
/** Share of the user's rated-up weight that earns the full climb. */
const RAIL_ORDER_FULL_SHARE = 0.5;

/**
 * Order the browse rails (languages, Hollywood, fresh, genres, classics) by
 * how much of what the user rates up they cover. Only the order changes:
 * which films each rail holds was settled above, so rails stay disjoint.
 * The rails pinned to the top (Top 10, "Because you liked", cross-language,
 * director) and the rails with no signal in the rating history (hidden
 * gems, world cinema) keep their place unless a climbing rail passes them.
 * Deterministic, and a no-op until the user has rated a handful of titles.
 */
function orderRailsForUser(shelves: Shelf[], taste: TasteSignals | null, railGenres: Record<string, string>): Shelf[] {
  const a = taste?.affinity;
  if (!a || a.positives < RAIL_ORDER_MIN_POSITIVES) return shelves;
  const share = (id: string): number => {
    if (id === "hollywood") return a.languages.en ?? 0;
    if (id.startsWith("matched-")) return a.languages[id.slice("matched-".length)] ?? 0;
    if (id in railGenres) return a.genres[railGenres[id]] ?? 0;
    if (id === "fresh") return a.recent;
    if (id === "classics") return a.classic;
    return 0;
  };
  const pinned = (id: string) =>
    id === "acclaimed" || id === "crosslang" || id === "director" || id.startsWith("because-");
  const firstBrowse = shelves.findIndex((sh) => !pinned(sh.id));
  if (firstBrowse < 0) return shelves;
  const head = shelves.slice(0, firstBrowse);
  const ranked = shelves.slice(firstBrowse).map((shelf, i) => {
    const climb = pinned(shelf.id) ? 0 : Math.round(RAIL_ORDER_MAX_CLIMB * Math.min(1, share(shelf.id) / RAIL_ORDER_FULL_SHARE));
    // A climbing rail lands just above the rail whose slot it reaches.
    return { shelf, i, rank: i - climb - (climb ? 0.5 : 0) };
  });
  ranked.sort((x, y) => x.rank - y.rank || x.i - y.i);
  return [...head, ...ranked.map((r) => r.shelf)];
}

/* ── Award winners rail ───────────────────────────────────────────────────
 * Not from the recommender: the newest Best Picture / Palme d'Or / Golden
 * Lion / National Film Award winners (Wikidata via /api/film/awards). Films
 * in the user's languages lead within the first page; later pages append
 * without moving cards already under the user's finger. Rated titles are
 * skipped. It is one rail among many, so the "70% of stacks from
 * preferred languages" rule still holds. */

export interface AwardRailItem {
  tmdb_id: number;
  title: string;
  year?: number;
  release_date: string | null;
  poster_path?: string;
  backdrop_path?: string;
  overview?: string;
  original_language?: string;
  runtime?: number | null;
  genres: string[];
  primary_genre?: string;
  award_year: number | null;
}

export function awardRecommendation(m: AwardRailItem): Recommendation {
  return {
    id: m.tmdb_id,
    tmdb_id: m.tmdb_id,
    title: m.title,
    year: m.year,
    release_date: m.release_date,
    poster_path: m.poster_path,
    backdrop_path: m.backdrop_path,
    overview: m.overview,
    original_language: m.original_language,
    runtime: m.runtime ?? undefined,
    genres: m.genres,
    primary_genre: m.primary_genre,
  };
}

export function buildAwardShelf(
  items: AwardRailItem[],
  preferences: RecommendationPreferences,
  seenIds?: Set<number>,
  firstPageLength = items.length
): Shelf | null {
  const langs = new Set(preferences.languages.map((l) => l.toLowerCase()));
  const seen = new Set<number>(seenIds);
  const fresh = (page: AwardRailItem[]) => page.filter((m) => {
    if (seen.has(m.tmdb_id)) return false;
    seen.add(m.tmdb_id);
    return true;
  });
  const firstPage = fresh(items.slice(0, firstPageLength));
  const laterPages = fresh(items.slice(firstPageLength));
  const mine = firstPage.filter((m) => m.original_language && langs.has(m.original_language));
  const rest = firstPage.filter((m) => !(m.original_language && langs.has(m.original_language)));
  const movies = [...mine, ...rest, ...laterPages].map(awardRecommendation);
  if (movies.length < 6) return null;
  return {
    id: "award-winners",
    title: "Award winners",
    subtitle: "Best Picture, Palme d'Or, Golden Lion and National Film Award winners",
    variant: "poster",
    movies,
  };
}
