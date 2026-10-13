import { NextRequest, NextResponse } from "next/server";
import { parseTmdbId } from "@/lib/tmdb-server";
import { guardPublicApi } from "@/lib/tmdb-guard";

const TMDB_BEARER = process.env.TMDB_BEARER_TOKEN || "";
const TMDB_HEADERS = {
  Authorization: `Bearer ${TMDB_BEARER}`,
  accept: "application/json",
};

type RawVideo = {
  iso_639_1: string;
  site: string;
  type: string;
  key: string;
  name: string;
  official?: boolean;
  published_at?: string;
  /** Max resolution TMDB recorded for the upload: 360, 480, 720, 1080… */
  size?: number;
};

// Human-readable language labels for trailer language pills
const LANG_LABELS: Record<string, string> = {
  // Indian
  en: "English", hi: "Hindi",   te: "Telugu",    ta: "Tamil",  ml: "Malayalam",
  kn: "Kannada", bn: "Bengali", mr: "Marathi",   pa: "Punjabi",
  gu: "Gujarati",or: "Odia",
  // East Asian
  ko: "Korean",  ja: "Japanese", zh: "Chinese", th: "Thai",
  vi: "Vietnamese", id: "Indonesian", ms: "Malay",
  // European
  es: "Spanish", fr: "French",  de: "German",  it: "Italian",
  pt: "Portuguese", ru: "Russian", tr: "Turkish",
  pl: "Polish",  nl: "Dutch",   sv: "Swedish",
  // Middle Eastern
  ar: "Arabic",  fa: "Persian",
};

// TMDB sometimes tags all videos as "en" even for dubbed regional trailers
// Sniff the video title for language keywords and re-bucket accordingly.
// Covers Indian regional + all major world languages.
const TITLE_LANG_PATTERNS: Array<{ pattern: RegExp; lang: string }> = [
  // ── Indian ──────────────────────────────────────────────────────────────
  { pattern: /\b(hindi|हिन्दी|हिंदी)\b/i,           lang: "hi" },
  { pattern: /\b(telugu|తెలుగు)\b/i,                lang: "te" },
  { pattern: /\b(tamil|தமிழ்)\b/i,                  lang: "ta" },
  { pattern: /\b(malayalam|മലയാളം)\b/i,             lang: "ml" },
  { pattern: /\b(kannada|ಕನ್ನಡ)\b/i,                lang: "kn" },
  { pattern: /\b(bengali|বাংলা|bangla)\b/i,          lang: "bn" },
  { pattern: /\b(marathi|मराठी)\b/i,                lang: "mr" },
  { pattern: /\b(punjabi|ਪੰਜਾਬੀ)\b/i,               lang: "pa" },
  { pattern: /\b(gujarati|ગુજરાતી)\b/i,             lang: "gu" },
  { pattern: /\b(odia|ଓଡ଼ିଆ|oriya)\b/i,             lang: "or" },
  // ── East Asian ──────────────────────────────────────────────────────────
  { pattern: /\b(korean|한국어|한국판)\b/i,              lang: "ko" },
  { pattern: /\b(japanese|日本語|日本版|日本語版)\b/i,   lang: "ja" },
  { pattern: /\b(chinese|mandarin|cantonese|中文|普通话|国语|粤语)\b/i, lang: "zh" },
  { pattern: /\b(thai|ภาษาไทย|ไทย)\b/i,              lang: "th" },
  { pattern: /\b(vietnamese|tiếng việt)\b/i,         lang: "vi" },
  { pattern: /\b(indonesian|bahasa indonesia)\b/i,   lang: "id" },
  { pattern: /\b(malay|bahasa melayu|bahasa malaysia)\b/i, lang: "ms" },
  // ── European ────────────────────────────────────────────────────────────
  { pattern: /\b(spanish|español|castellano)\b/i,    lang: "es" },
  { pattern: /\b(french|français|francais)\b/i,      lang: "fr" },
  { pattern: /\b(german|deutsch)\b/i,                lang: "de" },
  { pattern: /\b(italian|italiano)\b/i,              lang: "it" },
  { pattern: /\b(portuguese|português|portugues)\b/i,lang: "pt" },
  { pattern: /\b(russian|русский)\b/i,               lang: "ru" },
  { pattern: /\b(turkish|türkçe|turkce)\b/i,         lang: "tr" },
  { pattern: /\b(polish|polski)\b/i,                 lang: "pl" },
  { pattern: /\b(dutch|nederlands)\b/i,              lang: "nl" },
  { pattern: /\b(swedish|svenska)\b/i,               lang: "sv" },
  // ── Middle Eastern ──────────────────────────────────────────────────────
  { pattern: /\b(arabic|عربي|عربية)\b/i,             lang: "ar" },
  { pattern: /\b(persian|farsi|فارسی)\b/i,           lang: "fa" },
];


const ENGLISH_HINT = /\b(english|dub|dubbed)\b/i;

/**
 * Effective language of a video: a language named in its title wins (TMDB
 * tags are often wrong, e.g. Salaar's dubs are all "en"). For a non-English
 * title, an "en" tag with nothing in the title saying English/dub is the
 * original audio — Baahubali 2's Telugu trailer is tagged "en", and
 * "[Subtitled]" US trailers of Korean films carry the Korean audio.
 */
function sniffLang(video: RawVideo, original: string | null): string {
  for (const { pattern, lang } of TITLE_LANG_PATTERNS) {
    if (pattern.test(video.name)) return lang;
  }
  const tag = video.iso_639_1 ?? "null";
  if (original && original !== "en" && (tag === "en" || tag === "null") && !ENGLISH_HINT.test(video.name)) {
    return original;
  }
  return tag;
}

// Rank (lower is better):
//  1. HD uploads (720p+) first. Old titles often list a 360p "Original
//     Theatrical Trailer" next to 1080p re-uploads; the hero preview and the
//     player looked pixelated when the low-res one won.
//  2. Official Trailer > Trailer > Official Teaser > Teaser > rest.
//  3. Higher resolution, then a title that says "Official".
function rankVideo(v: RawVideo): number {
  const size = v.size ?? 0;
  const hd = size >= 720 ? 0 : 1;
  const type =
    v.official && v.type === "Trailer" ? 0
      : v.type === "Trailer" ? 1
        : v.official && v.type === "Teaser" ? 2
          : v.type === "Teaser" ? 3
            : 4;
  const res = size >= 2160 ? 0 : size >= 1440 ? 1 : size >= 1080 ? 2 : size >= 720 ? 3 : size >= 480 ? 4 : 5;
  const named = /\bofficial\b/i.test(v.name) ? 0 : 1;
  return hd * 1000 + type * 100 + res * 10 + named;
}


export type TrailerLanguage = { lang: string; label: string; key: string };
/** One playable trailer/teaser, ranked best-first within its language. */
export type TrailerVideo = {
  key: string;
  lang: string;
  /** Language name, e.g. "Japanese". */
  langLabel: string;
  /** Short pick label: "Trailer 1", "Trailer 2", "Teaser 1"… */
  label: string;
  /** TMDB's own title, e.g. "Official Trailer 3". */
  name: string;
  /** Max resolution TMDB recorded (720, 1080…), when known. */
  size: number | null;
};
export type TrailerResponse = {
  key: string | null;
  /** Best trailer per language (language switcher). */
  languages: TrailerLanguage[];
  /** Every trailer/teaser, grouped by language in `languages` order. */
  videos: TrailerVideo[];
};

// TMDB only honours the FIRST FIVE codes in include_video_language (a longer
// list silently drops the rest). So the list is built per title — its own
// language, English and untagged first, then Indian dubs and major world
// languages — and fetched five at a time in parallel, then merged.
const DUB_LANGS = ["hi", "te", "ta", "ml", "kn", "es", "fr", "ja", "ko", "zh", "de", "it", "pt", "ar", "ru"];
const LANG_CHUNK = 5;
/** Keep the player readable: at most this many languages, and per language
 *  up to 3 trailers — or, only when it has no trailer, up to 3 teasers. */
const MAX_LANGS = 8;
const PER_LANG = 3;

function videoLanguages(original: string | null): string[] {
  const orig = original && /^[a-z]{2}$/.test(original) ? original : null;
  return [...new Set([orig, "en", "null", ...DUB_LANGS].filter((l): l is string => !!l))];
}

const EMPTY: TrailerResponse = { key: null, languages: [], videos: [] };

export async function GET(req: NextRequest): Promise<NextResponse<TrailerResponse>> {
  const blocked = guardPublicApi(req);
  if (blocked) return NextResponse.json(EMPTY, { status: blocked.status, headers: blocked.headers });
  const tmdbId = parseTmdbId(req.nextUrl.searchParams.get("id"));
  if (!tmdbId) return NextResponse.json(EMPTY, { status: 400 });
  if (!TMDB_BEARER) return NextResponse.json(EMPTY);

  const get = (url: string) => fetch(url, { headers: TMDB_HEADERS, next: { revalidate: 86400 } });

  let original: string | null = null;
  const tryFetch = async (kind: "movie" | "tv"): Promise<RawVideo[] | null> => {
    const details = await get(`https://api.themoviedb.org/3/${kind}/${tmdbId}?language=en-US`);
    if (!details.ok) return null;
    original = ((await details.json()) as { original_language?: string }).original_language ?? null;
    const langs = videoLanguages(original);
    const chunks: string[][] = [];
    for (let i = 0; i < langs.length; i += LANG_CHUNK) chunks.push(langs.slice(i, i + LANG_CHUNK));
    const lists = await Promise.all(
      chunks.map(async (chunk) => {
        const res = await get(`https://api.themoviedb.org/3/${kind}/${tmdbId}/videos?include_video_language=${chunk.join(",")}`);
        if (!res.ok) return [] as RawVideo[];
        return ((await res.json()).results ?? []) as RawVideo[];
      })
    );
    const byKey = new Map<string, RawVideo>();
    for (const v of lists.flat()) if (!byKey.has(v.key)) byKey.set(v.key, v);
    return [...byKey.values()];
  };

  try {
    // kind=tv asks for the show only: TMDB ids are per type, so a show and a
    // movie can share a number. Without it, keep the movie-then-tv guess.
    const tvOnly = req.nextUrl.searchParams.get("kind") === "tv";
    const results = (tvOnly ? await tryFetch("tv") : (await tryFetch("movie")) ?? (await tryFetch("tv"))) ?? [];

    // Only Trailer/Teaser types — skip Clips, Featurettes, etc.
    const trailerResults = results.filter(
      (v) => v.site === "YouTube" && ["Trailer", "Teaser"].includes(v.type)
    );

    // Group by effective language (title hints, then corrected TMDB tag).
    const byLang: Record<string, RawVideo[]> = {};
    for (const v of trailerResults) {
      const lang = sniffLang(v, original);
      (byLang[lang] ??= []).push(v);
    }

    // Per language: its trailers, or — only if it has none — its teasers;
    // best first (HD, official), at most PER_LANG.
    const picks: Record<string, RawVideo[]> = {};
    for (const [lang, list] of Object.entries(byLang)) {
      const trailers = list.filter((v) => v.type === "Trailer");
      const chosen = (trailers.length ? trailers : list.filter((v) => v.type === "Teaser"))
        .sort((a, b) => rankVideo(a) - rankVideo(b))
        .slice(0, PER_LANG);
      if (chosen.length) picks[lang] = chosen;
    }

    // Original language first, then English, then the rest by quality.
    const langOrder = Object.keys(picks)
      .sort((a, b) => {
        const pa = a === original ? 0 : a === "en" ? 1 : 2;
        const pb = b === original ? 0 : b === "en" ? 1 : 2;
        return pa - pb || rankVideo(picks[a][0]) - rankVideo(picks[b][0]);
      })
      .slice(0, MAX_LANGS);
    const labelOf = (lang: string) => LANG_LABELS[lang] ?? (lang === "null" ? "Other" : lang.toUpperCase());

    const languages: TrailerLanguage[] = langOrder.map((lang) => ({
      lang,
      label: labelOf(lang),
      key: picks[lang][0].key,
    }));

    const videos: TrailerVideo[] = langOrder.flatMap((lang) =>
      picks[lang].map((v, i) => ({
        key: v.key,
        lang,
        langLabel: labelOf(lang),
        label: `${v.type} ${i + 1}`,
        name: v.name,
        size: v.size ?? null,
      }))
    );

    // The single best video overall (HD first) — what hero previews play.
    const best = langOrder.map((l) => picks[l][0]).sort((a, b) => rankVideo(a) - rankVideo(b))[0];
    const key = best?.key ?? null;
    return NextResponse.json({ key, languages, videos });
  } catch {
    return NextResponse.json(EMPTY);
  }
}
