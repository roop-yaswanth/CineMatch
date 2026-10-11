import { languageLabel, type HistoryItem, type Recommendation } from "@/lib/api";

/**
 * Client-side taste signals derived from the user's own rating history.
 * Everything shown to the user as a "why" is built from these facts — the
 * recommendation payload carries no model score, so we never invent a
 * match percentage.
 */
export interface TasteSignals {
  /** Primary genres of loved/liked titles, most frequent first. */
  topGenres: string[];
  /** Original languages of loved/liked titles, most frequent first. */
  topLanguages: string[];
}

export interface TasteAnchor {
  tmdbId: number;
  title: string;
  year?: number;
  language?: string;
  genre?: string;
}

const POSITIVE = new Set(["love", "like"]);

function rankKeys(counts: Map<string, number>, min = 1): string[] {
  return [...counts.entries()]
    .filter(([k, n]) => k && n >= min)
    .sort((a, b) => b[1] - a[1])
    .map(([k]) => k);
}

export function deriveTaste(history: HistoryItem[]): TasteSignals {
  const genres = new Map<string, number>();
  const langs = new Map<string, number>();
  for (const h of history) {
    if (!POSITIVE.has(h.rating)) continue;
    const w = h.rating === "love" ? 2 : 1;
    if (h.primary_genre) genres.set(h.primary_genre, (genres.get(h.primary_genre) ?? 0) + w);
    if (h.original_language) langs.set(h.original_language, (langs.get(h.original_language) ?? 0) + w);
  }
  return { topGenres: rankKeys(genres, 2), topLanguages: rankKeys(langs, 2) };
}

/**
 * Up to `max` anchors for "Because you liked …" rails: a title liked in this
 * visit first (so the page visibly responds to the user), then the most
 * recent loves, then likes. History arrives newest-first from the API.
 */
export function pickAnchors(
  history: HistoryItem[],
  live: TasteAnchor | null,
  max = 2
): TasteAnchor[] {
  const out: TasteAnchor[] = [];
  const seen = new Set<number>();
  const push = (a: TasteAnchor) => {
    if (out.length >= max || !a.tmdbId || seen.has(a.tmdbId)) return;
    seen.add(a.tmdbId);
    out.push(a);
  };
  if (live) push(live);
  const fromHistory = (rating: string) =>
    history
      .filter((h) => h.rating === rating && h.title)
      .forEach((h) =>
        push({
          tmdbId: Number(h.tmdb_id),
          title: h.title,
          year: h.year,
          language: h.original_language,
          genre: h.primary_genre,
        })
      );
  fromHistory("love");
  fromHistory("like");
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
