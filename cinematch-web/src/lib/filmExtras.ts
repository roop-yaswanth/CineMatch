"use client";

import type { FilmExtras, FilmExtrasResponse, AwardShelfId } from "@/lib/film-extras-core";
import type { ExploreMovie } from "@/lib/api";

/**
 * Browser side of /api/film/extras and /api/film/awards. Never throws:
 * null means "show the sheet as it always was". Data is kept for the page's
 * lifetime; a null answer is asked again on the next open (the CDN answers
 * those quickly).
 */
const extrasCache = new Map<number, Promise<FilmExtras | null>>();

export function fetchFilmExtras(tmdbId: number): Promise<FilmExtras | null> {
  let p = extrasCache.get(tmdbId);
  if (!p) {
    p = fetch(`/api/film/extras?id=${tmdbId}`)
      .then((r) => (r.ok ? (r.json() as Promise<FilmExtrasResponse>) : { extras: null }))
      .then((d) => d?.extras ?? null)
      .catch(() => null);
    p.then((extras) => {
      if (!extras) extrasCache.delete(tmdbId);
    });
    extrasCache.set(tmdbId, p);
  }
  return p;
}

export interface AwardShelfMovie extends ExploreMovie {
  award_year: number | null;
}

/** Every winner of one award, newest first. Throws on failure (Explore shows its error state). */
export async function fetchAwardShelf(award: AwardShelfId): Promise<AwardShelfMovie[]> {
  const res = await fetch(`/api/film/awards?award=${award}`);
  if (!res.ok) throw new Error(`Award shelf failed: ${res.status}`);
  const d = (await res.json()) as { results?: AwardShelfMovie[] };
  return d.results ?? [];
}
