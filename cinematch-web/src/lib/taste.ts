import { languageLabel, type HistoryItem, type Recommendation } from "@/lib/api";

/**
 * Client-side taste signals derived from the user's own rating history.
 * Everything shown to the user as a "why" is built from these facts — the
 * recommendation payload carries no model score, so we never invent a
 * match percentage.
 */
export interface TasteSignals {
  /** Primary genres the user rates up, strongest first. Dislikes count
   *  against a genre, so one the user is split on does not qualify. */
  topGenres: string[];
  /** Original languages the user rates up, strongest first (dislikes count
   *  against, as for genres). */
  topLanguages: string[];
  /** Primary genres the user has turned down more than they have taken up:
   *  never claimed as a favourite, and last in line for a rail of their own. */
  avoidGenres: string[];
  /** Loved then liked titles, newest first: what a card can be "like". */
  rated: { title: string; genre?: string; language?: string }[];
  /** How the user's rated-up titles are spread, for ordering rails. Absent
   *  on signals built by hand (tests, old callers): rails keep their order. */
  affinity?: TasteAffinity;
}

/** Shares (0-1) of the user's positive rating weight. A genre or language
 *  the user rates down as often as up has no share. */
export interface TasteAffinity {
  /** Loved/liked titles behind these shares: the evidence they rest on. */
  positives: number;
  genres: Record<string, number>;
  languages: Record<string, number>;
  /** Share released in the last three years. */
  recent: number;
  /** Share released before 2000. */
  classic: number;
}

export interface TasteAnchor {
  tmdbId: number;
  title: string;
  year?: number;
  language?: string;
  genre?: string;
}

/** BGE-M3 cosine (overview embeddings) above which a pick reads as "like"
 *  a rated title. The backend sends the nearest one whatever its cosine.
 *  Every pick's nearest is ≥ ~0.58 (median ~0.68): from ~0.73 the pairs
 *  read right (Encanto ← Coco 0.74), below ~0.70 they mostly don't
 *  (Wonder ← Interstellar 0.69). Keeps roughly the top quarter. */
const LIKE_MIN_SIM = 0.73;

function rankKeys(counts: Map<string, number>, min = 1): string[] {
  return [...counts.entries()]
    .filter(([k, n]) => k && n >= min)
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);
}

/** Net weight of one rating: a love counts double a like, and a dislike
 *  cancels one like. Skips and watchlist adds say nothing about taste. */
const RATING_WEIGHT: Record<string, number> = { love: 2, like: 1, dislike: -1 };

/** A genre is "avoided" only on repeated evidence: one disliked drama is a
 *  verdict on that film, not on dramas. */
const AVOID_MIN_DISLIKES = 2;

export function deriveTaste(history: HistoryItem[]): TasteSignals {
  const genres = new Map<string, number>();
  const langs = new Map<string, number>();
  const genreDislikes = new Map<string, number>();
  for (const h of history) {
    const w = RATING_WEIGHT[h.rating];
    if (!w) continue;
    if (h.primary_genre) {
      genres.set(h.primary_genre, (genres.get(h.primary_genre) ?? 0) + w);
      if (w < 0) genreDislikes.set(h.primary_genre, (genreDislikes.get(h.primary_genre) ?? 0) + 1);
    }
    if (h.original_language) langs.set(h.original_language, (langs.get(h.original_language) ?? 0) + w);
  }
  // Most-disliked first; only genres whose dislikes outweigh the likes.
  const avoidGenres = [...genreDislikes.entries()]
    .filter(([g, n]) => n >= AVOID_MIN_DISLIKES && (genres.get(g) ?? 0) < 0)
    .sort((a, b) => (genres.get(a[0]) ?? 0) - (genres.get(b[0]) ?? 0))
    .map(([g]) => g);
  const rated = ["love", "like"].flatMap((r) =>
    history
      .filter((h) => h.rating === r && h.title)
      .map((h) => ({ title: h.title, genre: h.primary_genre, language: h.original_language }))
  );
  return { topGenres: rankKeys(genres, 2), topLanguages: rankKeys(langs, 2), avoidGenres, rated, affinity: deriveAffinity(history, genres, langs) };
}

function shares(net: Map<string, number>): Record<string, number> {
  const positive = [...net.entries()].filter(([k, w]) => k && w > 0);
  const total = positive.reduce((sum, [, w]) => sum + w, 0);
  return Object.fromEntries(positive.map(([k, w]) => [k, w / total]));
}

function deriveAffinity(history: HistoryItem[], genres: Map<string, number>, langs: Map<string, number>): TasteAffinity {
  const thisYear = new Date().getFullYear();
  let positives = 0, dated = 0, recent = 0, classic = 0;
  for (const h of history) {
    const w = RATING_WEIGHT[h.rating];
    if (!w || w < 0) continue;
    positives++;
    const year = Number(h.year);
    if (!Number.isFinite(year) || year <= 0) continue;
    dated += w;
    if (year >= thisYear - 2) recent += w;
    if (year < 2000) classic += w;
  }
  return {
    positives,
    genres: shares(genres),
    languages: shares(langs),
    recent: dated ? recent / dated : 0,
    classic: dated ? classic / dated : 0,
  };
}

/**
 * Up to `max` anchors for "Because you liked …" rails: a title liked in this
 * visit first (so the page visibly responds to the user), then the most
 * recent loves, then likes. History arrives newest-first from the API.
 *
 * With `preferred` (the user's languages), titles in those languages come
 * first in each of those steps. An anchor rail is filled from the preferred
 * languages only, so a recent love in another language used to head a rail
 * of weak cross-language guesses ("Because you liked Mirchi": Minari, 8
 * Mile) while good own-language anchors went unused. Other-language titles
 * still anchor when nothing else is rated; bridging them is the
 * cross-language rail's job (call without `preferred` for that).
 */
export function pickAnchors(
  history: HistoryItem[],
  live: TasteAnchor | null,
  max = 2,
  preferred: string[] = []
): TasteAnchor[] {
  const out: TasteAnchor[] = [];
  const seen = new Set<number>();
  const push = (a: TasteAnchor) => {
    if (out.length >= max || !a.tmdbId || seen.has(a.tmdbId)) return;
    seen.add(a.tmdbId);
    out.push(a);
  };
  const prefs = new Set(preferred.map((l) => l.toLowerCase()).filter(Boolean));
  const inPrefs = (language?: string) => prefs.size === 0 || prefs.has((language ?? "").toLowerCase());
  const fromHistory = (rating: string, own: boolean) =>
    history
      .filter((h) => h.rating === rating && h.title && inPrefs(h.original_language) === own)
      .forEach((h) =>
        push({
          tmdbId: Number(h.tmdb_id),
          title: h.title,
          year: h.year,
          language: h.original_language,
          genre: h.primary_genre,
        })
      );
  for (const own of prefs.size ? [true, false] : [true]) {
    if (live && inPrefs(live.language) === own) push(live);
    fromHistory("love", own);
    fromHistory("like", own);
  }
  return out;
}

const CURRENT_YEAR = new Date().getFullYear();

function formatVotes(v: number): string {
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(1).replace(/\.0$/, "")}M`;
  if (v >= 1_000) return `${Math.round(v / 1_000)}K`;
  return String(v);
}

/**
 * One short, specific, *true* sentence on why a title is on the billboard.
 * Ordered by persuasive strength: a personal genre/language match beats raw
 * acclaim, which beats recency.
 */
export function whyForYou(m: Recommendation, taste: TasteSignals | null): string | undefined {
  const genres = m.genres?.length ? m.genres : m.primary_genre ? [m.primary_genre] : [];
  const lang = m.original_language ?? "";
  const favGenre = taste?.topGenres.find((g) => genres.includes(g));
  const favLang = taste?.topLanguages.slice(0, 2).includes(lang) && lang !== "en";
  const rating = m.imdb_rating ?? 0;
  const votes = m.imdb_votes ?? 0;
  const year = typeof m.year === "number" ? m.year : parseInt(String(m.year ?? ""), 10);

  if (m.because_title && m.because_title !== m.title && (m.because_sim ?? 0) >= LIKE_MIN_SIM) {
    return `Close in story to ${m.because_title}, one of your favourites`;
  }
  if (favGenre && favLang) return `${languageLabel(lang)} ${favGenre.toLowerCase()} — two things you keep loving`;
  if (favGenre) return `Because ${favGenre.toLowerCase()} is one of your most-loved genres`;
  if (favLang) return `More ${languageLabel(lang)} cinema, which you rate highly`;
  // Model signals (per-bucket normalised; top-quartile only so the line
  // means something): XSimGCL collaborative and BGE-M3 semantic similarity.
  if ((m.cf_score ?? 0) >= 0.75) return "Viewers with taste like yours rate it highly";
  if ((m.semantic_score ?? 0) >= 0.75) return "Close in story and tone to films you've loved";
  if (rating >= 8 && votes >= 20_000) return `IMDb ${rating.toFixed(1)} from ${formatVotes(votes)} viewers`;
  if (year >= CURRENT_YEAR - 1) return "New this year and picked for your profile";
  return undefined;
}

/** What a rail is already about, so its cards don't repeat its header. */
export interface RailTheme {
  genre?: string;
  language?: string;
  fresh?: boolean;
  gems?: boolean;
}

/** Same reason on at most this many cards of one rail: a line seen on
 *  every other card stops reading as a reason. */
const REASON_REPEAT_CAP = 2;

/**
 * One short line per poster on why it is in this rail: every line is a fact
 * (a model signal above the top-quartile cut, a rated title it shares genre
 * and language with, release year, vote mass), never a made-up percentage.
 * Short enough for a phone card (~106px): every fixed line is under 20
 * characters so it is never cut off. Cards with nothing true and new
 * to say get no line.
 */
export function cardReasons(movies: Recommendation[], taste: TasteSignals | null, theme: RailTheme = {}): Recommendation[] {
  const used = new Map<string, number>();
  const likeUsed = new Map<string, number>();
  return movies.map((m) => {
    const genres = m.genres?.length ? m.genres : m.primary_genre ? [m.primary_genre] : [];
    const lang = m.original_language ?? "";
    const sem = m.semantic_score ?? 0;
    const cf = m.cf_score ?? 0;
    const votes = m.imdb_votes ?? 0;
    const year = typeof m.year === "number" ? m.year : parseInt(String(m.year ?? ""), 10);
    const candidates: string[] = [];

    // The rated title this pick is closest to. The backend measures it
    // (BGE-M3 cosine against each liked/loved title); older payloads fall
    // back to a rated title sharing genre and language with a decent
    // semantic score.
    if (m.because_sim != null) {
      const t = m.because_title;
      if (t && t !== m.title && m.because_sim >= LIKE_MIN_SIM && (likeUsed.get(t) ?? 0) < REASON_REPEAT_CAP) {
        candidates.push(`Like ${t}`);
      }
    } else if (sem >= 0.4 && taste) {
      const near =
        taste.rated.find((r) => r.genre && r.genre === m.primary_genre && r.language === lang && r.title !== m.title) ??
        taste.rated.find((r) => r.genre && genres.includes(r.genre) && r.language === lang && r.title !== m.title);
      if (near && (likeUsed.get(near.title) ?? 0) < REASON_REPEAT_CAP) candidates.push(`Like ${near.title}`);
    }
    if (cf >= 0.75) candidates.push("Your crowd loves it");
    if (sem >= 0.75) candidates.push("Your kind of story");
    if (!theme.gems && votes > 0 && votes < 5_000 && (m.imdb_rating ?? 0) >= 7.3) candidates.push("Under the radar");
    if (!theme.fresh && year >= CURRENT_YEAR - 1) candidates.push("New this year");
    if (!theme.language && lang && lang !== "en" && taste?.topLanguages.slice(0, 2).includes(lang)) {
      candidates.push(`More ${languageLabel(lang)}`);
    }
    // Last resort, and only the single most-loved genre: most films are a
    // drama or an action film, so a broader match says nothing.
    const favGenre = taste?.topGenres[0];
    if (favGenre && favGenre !== theme.genre && genres.includes(favGenre)) candidates.push("Your top genre");

    // "Like …" lines are capped per title above; the rest per line.
    const pick = candidates.find((c) => c.startsWith("Like ") || (used.get(c) ?? 0) < REASON_REPEAT_CAP);
    if (!pick) return m;
    used.set(pick, (used.get(pick) ?? 0) + 1);
    if (pick.startsWith("Like ")) {
      const t = pick.slice(5);
      likeUsed.set(t, (likeUsed.get(t) ?? 0) + 1);
    }
    return { ...m, cardReason: pick };
  });
}

/** The user's preferred languages other than the anchor's own (at most 4,
 *  the backend's cap): where a cross-language rail looks for its matches. */
export function crossLanguageTargets(anchor: TasteAnchor, preferred: string[]): string[] {
  const own = (anchor.language ?? "").toLowerCase();
  if (!own) return [];
  return [...new Set(preferred.map((l) => l.toLowerCase()))].filter((l) => l && l !== own).slice(0, 4);
}

/** Languages a "Because you liked" rail draws from: the anchor's own first
 *  when the user prefers it (or set no preference), then their others, at
 *  most 4. Rails stay inside the preferred languages. */
export function anchorRailLanguages(anchor: TasteAnchor, preferred: string[]): string[] {
  const own = (anchor.language ?? "").toLowerCase();
  const prefs = [...new Set(preferred.map((l) => l.toLowerCase()))].filter(Boolean);
  if (prefs.length === 0) return own ? [own] : [];
  return (prefs.includes(own) ? [own, ...prefs.filter((l) => l !== own)] : prefs).slice(0, 4);
}

/** One rail from per-language matches: two of the anchor's own language for
 *  every one of the others (taken in turn), so the rail reads as "more like
 *  it" while still crossing languages. */
export function blendAnchorMatches(byLanguage: Record<string, Recommendation[]>, ownLanguage: string): Recommendation[] {
  const own = [...(byLanguage[ownLanguage.toLowerCase()] ?? [])];
  const others = Object.entries(byLanguage)
    .filter(([lang]) => lang !== ownLanguage.toLowerCase())
    .map(([, movies]) => [...movies]);
  const out: Recommendation[] = [];
  let turn = 0;
  while (own.length || others.some((l) => l.length)) {
    for (let i = 0; i < 2 && own.length; i++) out.push(own.shift()!);
    const live = others.filter((l) => l.length);
    if (live.length) out.push(live[turn++ % live.length].shift()!);
  }
  return out;
}
