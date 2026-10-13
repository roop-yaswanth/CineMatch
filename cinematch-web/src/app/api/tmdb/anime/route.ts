import { NextRequest, NextResponse } from "next/server";

// Cache resolved anime IDs in memory
const memoryCache = new Map<string, number>();

// Known direct mappings for immediate zero-latency resolution
const KNOWN_ANIME_MAP: Record<string, number> = {
  // One Piece 1999 Anime
  "37854": 21,
  "one piece:1999": 21,
  "one piece": 21,
  // The One Piece (Upcoming remake)
  "241709": 171630,
  "242385": 171630,
  "the one piece": 171630,
  // Naruto
  "46260": 20,
  "naruto": 20,
  "naruto shippuden": 1735,
  "31910": 1735,
  // Bleach
  "30984": 269,
  "bleach": 269,
  // Attack on Titan
  "1429": 16498,
  "attack on titan": 16498,
  "shingeki no kyojin": 16498,
  // Death Note
  "1399": 1535,
  "death note": 1535,
  // Fullmetal Alchemist: Brotherhood
  "5114": 5114,
  "fullmetal alchemist brotherhood": 5114,
  // Demon Slayer
  "85937": 101922,
  "demon slayer": 101922,
  "kimetsu no yaiba": 101922,
  // Jujutsu Kaisen
  "95479": 113415,
  "jujutsu kaisen": 113415,
  // Hunter x Hunter (2011)
  "46298": 11061,
  "hunter x hunter": 11061,
};

const GRAPHQL_QUERY_WITH_YEAR = `
query ($search: String, $year: Int) {
  Media (search: $search, seasonYear: $year, type: ANIME) {
    id
    idMal
    title { romaji english }
    seasonYear
  }
}
`;

const GRAPHQL_QUERY_NO_YEAR = `
query ($search: String) {
  Media (search: $search, type: ANIME) {
    id
    idMal
    title { romaji english }
    seasonYear
  }
}
`;

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const title = (searchParams.get("title") || "").trim();
  const yearStr = searchParams.get("year");
  const tmdbId = (searchParams.get("tmdbId") || "").trim();
  const year = yearStr ? parseInt(yearStr, 10) || null : null;

  // 1. Direct match by TMDB ID
  if (tmdbId && KNOWN_ANIME_MAP[tmdbId]) {
    return NextResponse.json({ success: true, anilistId: KNOWN_ANIME_MAP[tmdbId] });
  }

  // 2. Direct match by Title[:Year]
  const titleKey = title.toLowerCase().replace(/[^a-z0-9 ]/g, "").trim();
  if (titleKey) {
    if (year && KNOWN_ANIME_MAP[`${titleKey}:${year}`]) {
      return NextResponse.json({ success: true, anilistId: KNOWN_ANIME_MAP[`${titleKey}:${year}`] });
    }
    if (KNOWN_ANIME_MAP[titleKey]) {
      return NextResponse.json({ success: true, anilistId: KNOWN_ANIME_MAP[titleKey] });
    }
  }

  // Check cache
  const cacheKey = `${tmdbId}:${titleKey}:${year ?? ""}`;
  if (memoryCache.has(cacheKey)) {
    return NextResponse.json({ success: true, anilistId: memoryCache.get(cacheKey) });
  }

  if (!title) {
    return NextResponse.json({ success: false, error: "Title is required" }, { status: 400 });
  }

  // 3. Resolve via AniList GraphQL
  try {
    const attempts = [
      ...(year ? [{ query: GRAPHQL_QUERY_WITH_YEAR, variables: { search: title, year } }] : []),
      { query: GRAPHQL_QUERY_NO_YEAR, variables: { search: title } },
    ];

    for (const attempt of attempts) {
      const res = await fetch("https://graphql.anilist.co", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "User-Agent": "CineMatch/1.0",
        },
        body: JSON.stringify(attempt),
        next: { revalidate: 86400 * 7 },
      });

      if (!res.ok) continue;
      const data = await res.json();
      const media = data?.data?.Media;
      if (media?.id) {
        memoryCache.set(cacheKey, media.id);
        return NextResponse.json(
          { success: true, anilistId: media.id, idMal: media.idMal },
          {
            headers: {
              "Cache-Control": "public, max-age=86400, s-maxage=604800, stale-while-revalidate=86400",
            },
          }
        );
      }
    }
  } catch (e) {
    console.warn("[anime-resolver] Failed to resolve anime from AniList:", e);
  }

  return NextResponse.json({ success: false, error: "Anime not found on AniList" });
}
