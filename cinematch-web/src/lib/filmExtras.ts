"use client";

import { mergeExtras, type ExtrasPart, type FilmExtras, type FilmExtrasResponse } from "@/lib/film-extras-core";

/**
 * Browser side of /api/film/extras. The sheet asks for both halves at once
 * (`scores` from MDBList is fast, `facts` from Wikidata can take a few
 * seconds cold) and shows each as it lands. Never throws: null means "show
 * the sheet as it always was". Data is kept for the page's lifetime; a null
 * answer is asked again on the next open (the CDN answers those quickly).
 */
const cache = new Map<string, Promise<FilmExtras | null>>();

function fetchPart(tmdbId: number, part: ExtrasPart): Promise<FilmExtras | null> {
  const key = `${tmdbId}:${part}`;
  let p = cache.get(key);
  if (!p) {
    p = fetch(`/api/film/extras?id=${tmdbId}&part=${part}`)
      .then((r) => (r.ok ? (r.json() as Promise<FilmExtrasResponse>) : { extras: null }))
      .then((d) => d?.extras ?? null)
      .catch(() => null);
    p.then((extras) => {
      if (!extras) cache.delete(key);
    });
    cache.set(key, p);
  }
  return p;
}

/** Calls `onUpdate` with the merged extras each time a half arrives. Returns a cancel function. */
export function loadFilmExtras(tmdbId: number, onUpdate: (extras: FilmExtras | null) => void): () => void {
  let cancelled = false;
  let scores: FilmExtras | null = null;
  let facts: FilmExtras | null = null;
  const push = () => {
    if (!cancelled) onUpdate(mergeExtras(scores, facts));
  };
  fetchPart(tmdbId, "scores").then((d) => {
    scores = d;
    push();
  });
  fetchPart(tmdbId, "facts").then((d) => {
    facts = d;
    push();
  });
  return () => {
    cancelled = true;
  };
}
