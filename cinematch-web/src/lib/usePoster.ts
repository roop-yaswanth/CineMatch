"use client";

import { useState, useEffect } from "react";
import { posterUrl, fetchTmdbArt, peekTmdbArt, type TmdbArtMeta } from "@/lib/api";

/**
 * Subscribe to the shared TMDB artwork cache for one title. Starts from the
 * synchronous cache (so a remount paints resolved art on the first frame)
 * and only hits the network when `enabled` — callers pass false to defer
 * the lookup until the item is near the viewport or actually needed.
 */
function useTmdbArt(tmdbId: number, enabled: boolean): TmdbArtMeta | undefined {
  const [fetched, setFetched] = useState<{ tmdbId: number; meta: TmdbArtMeta } | null>(null);
  const cached = peekTmdbArt(tmdbId);

  useEffect(() => {
    if (!enabled || !tmdbId || cached) return;
    let cancelled = false;
    fetchTmdbArt(tmdbId).then((meta) => {
      if (!cancelled && meta) setFetched({ tmdbId, meta });
    });
    return () => { cancelled = true; };
  }, [tmdbId, enabled, cached]);

  return cached ?? (fetched?.tmdbId === tmdbId ? fetched.meta : undefined);
}

/**
 * Hook that returns a poster URL.
 *
 * 1. If the movie has no poster_path, fetches one from TMDB (via /api/tmdb).
 * 2. If the movie is non-English, swaps in TMDB's English-language poster
 *    variant when one exists (/api/tmdb returns an English-preferred
 *    poster_path); if no English artwork exists the original poster stays —
 *    results are cached client-side (LRU) and server-side (24h data cache),
 *    so grids of regional movies cost at most one lookup per title.
 *
 * `enabled = false` defers the lookup (the original poster_path still
 * renders); flip it once the card is near the viewport.
 */
export function usePoster(
  posterPath: string | null | undefined,
  tmdbId: number,
  size = "w500",
  originalLanguage?: string | null,
  enabled = true
): string {
  const wantsEnglishArt = originalLanguage != null && originalLanguage !== "en";
  const needsLookup = !posterPath || wantsEnglishArt;
  const art = useTmdbArt(tmdbId, enabled && needsLookup);

  // Only override when a lookup was actually wanted; keeps English movies
  // and pre-resolved posters untouched when no better art exists.
  const resolvedPath = needsLookup && art?.poster_path ? art.poster_path : posterPath;
  return posterUrl(resolvedPath, size);
}

/** Warm the artwork cache for titles that arrived without a backdrop. */
export async function prefetchBackdrops(
  movies: Array<{ backdrop_path?: string; id: number; tmdb_id?: number }>
): Promise<void> {
  const missing = movies.filter((m) => !m.backdrop_path || !m.backdrop_path.trim());
  await Promise.allSettled(missing.map((m) => fetchTmdbArt(m.tmdb_id ?? m.id)));
}

export function useBackdrop(
  backdropPath: string | null | undefined,
  tmdbId: number,
  size: "w780" | "w1280" | "original" = "w1280",
  enabled = true
): { src: string | null; loading: boolean } {
  const initialPath = backdropPath && backdropPath.trim() ? backdropPath.trim() : null;
  const art = useTmdbArt(tmdbId, enabled && !initialPath);
  const effectivePath = initialPath || art?.backdrop_path || null;

  return {
    src: effectivePath ? posterUrl(effectivePath, size) : null,
    loading: !initialPath && enabled && art === undefined,
  };
}

/** TMDB title-treatment logo (transparent PNG), or null when none exists. */
export function useTitleLogo(tmdbId: number, enabled = true): string | null {
  return useTmdbArt(tmdbId, enabled)?.logo_path ?? null;
}
