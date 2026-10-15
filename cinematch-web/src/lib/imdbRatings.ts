"use client";

import { useEffect, useSyncExternalStore } from "react";

import { fetchSameOrigin } from "@/lib/api";

/**
 * IMDb ratings for cards that only came with TMDB data (Explore, search,
 * people's credits, award rails). Every card asks with `useImdbRating`;
 * requests made within a short window go out together as one call to the
 * backend's `/api/imdb/ratings` (≤ 40 ids per call: catalog first, live IMDb
 * for the rest). A title IMDb doesn't know shows no score: a TMDB average is
 * never shown in IMDb's place (see design-system/components/Score.tsx).
 */

const BATCH = 40;
const WINDOW_MS = 40;

/** tmdbId → rating (null = IMDb has none). Missing key = not asked yet. */
const known = new Map<number, number | null>();
const pending = new Set<number>();
const inFlight = new Set<number>();
const listeners = new Set<() => void>();
let version = 0;
let timer: ReturnType<typeof setTimeout> | null = null;
/** After a failed call (backend asleep), stop asking until the page reloads. */
let backendDown = false;

function emit() {
  version++;
  listeners.forEach((l) => l());
}

async function flush() {
  timer = null;
  const ids = [...pending];
  pending.clear();
  for (let i = 0; i < ids.length; i += BATCH) {
    const chunk = ids.slice(i, i + BATCH);
    chunk.forEach((id) => inFlight.add(id));
    try {
      const res = await fetchSameOrigin(`/api/imdb/ratings?ids=${chunk.join(",")}`);
      if (!res.ok) throw new Error(String(res.status));
      const d = (await res.json()) as { items?: Record<string, { rating?: number }> };
      for (const id of chunk) {
        const r = Number(d.items?.[id]?.rating);
        known.set(id, Number.isFinite(r) && r > 0 ? r : null);
      }
    } catch {
      backendDown = true;
    } finally {
      chunk.forEach((id) => inFlight.delete(id));
    }
  }
  emit();
}

function request(id: number) {
  if (backendDown || known.has(id) || inFlight.has(id) || pending.has(id)) return;
  pending.add(id);
  if (!timer) timer = setTimeout(flush, WINDOW_MS);
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

/**
 * The IMDb rating to show for a title: `given` when the card already has
 * one, else looked up (only while `enabled`, e.g. once the card nears the
 * viewport). Formatted "8.4", or null.
 */
export function useImdbRating(tmdbId: number | null | undefined, given: number | null | undefined, enabled = true): string | null {
  const has = typeof given === "number" && given > 0;
  useEffect(() => {
    if (!has && enabled && tmdbId && tmdbId > 0) request(tmdbId);
  }, [has, enabled, tmdbId]);
  useSyncExternalStore(subscribe, () => version, () => 0);
  if (has) return (given as number).toFixed(1);
  const r = tmdbId ? known.get(tmdbId) : null;
  return r ? r.toFixed(1) : null;
}
