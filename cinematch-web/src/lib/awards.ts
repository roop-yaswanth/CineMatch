"use client";

import { useEffect, useSyncExternalStore } from "react";

import type { AwardIndex, AwardIndexResponse, AwardKey } from "@/lib/film-extras-core";
import type { AwardRailMovie } from "@/lib/film-extras-server";

/**
 * Which films won an award we badge (Best Picture, Palme d'Or, Golden Lion,
 * National Film Award), for the `AwardPill` on every poster. The index is
 * a few KB, fetched once per page load (`/api/film/awards?view=index`,
 * CDN-cached a day) the first time any card asks.
 */

let index: AwardIndex | null = null;
let loading: Promise<void> | null = null;
const listeners = new Set<() => void>();

function load() {
  if (index || loading) return;
  loading = fetch("/api/film/awards?view=index")
    .then((r) => (r.ok ? (r.json() as Promise<AwardIndexResponse>) : null))
    .then((d) => {
      index = d?.index ?? {};
      listeners.forEach((l) => l());
    })
    .catch(() => {
      // Offline or Wikidata down: no pills this visit, never an error.
      index = {};
    });
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function useAward(tmdbId: number | null | undefined): { award: AwardKey; year: number | null } | null {
  useEffect(load, []);
  const idx = useSyncExternalStore(subscribe, () => index, () => null);
  return tmdbId && idx ? idx[tmdbId] ?? null : null;
}

export type { AwardRailMovie };

/** The dashboard rail (newest winners across the awards). Throws on failure. */
export async function fetchAwardRail(): Promise<AwardRailMovie[]> {
  const res = await fetch("/api/film/awards?view=rail");
  if (!res.ok) throw new Error(`Award rail failed: ${res.status}`);
  const d = (await res.json()) as { results?: AwardRailMovie[] };
  return d.results ?? [];
}
