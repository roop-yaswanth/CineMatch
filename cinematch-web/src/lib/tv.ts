"use client";

import { useSyncExternalStore } from "react";
import type { MouseEvent } from "react";

/**
 * TV shows (series, anime, cartoons) inside CineMatch.
 *
 * Recommendations are movie-only, so shows only appear through search and
 * people's credits. By default those open on TMDB in a new tab; with the
 * "Open shows in CineMatch" setting on, they open the in-app show page
 * (`ShowViewer`, mounted once in the root layout) with seasons and episodes.
 *
 * TMDB ids are per type: show 1399 and movie 1399 are different titles, so
 * every TV request here says `kind=tv` explicitly.
 */

/* ── Contract types (shared with /api/tmdb/tv routes) ─────────────────── */

export interface TvEpisodeRef {
  season_number: number;
  episode_number: number;
  name: string | null;
  air_date: string | null;
}

export interface TvSeasonSummary {
  season_number: number;
  name: string;
  episode_count: number;
  air_year: number | null;
  poster_path: string | null;
}

export interface TvCastMember {
  id: number;
  name: string;
  character: string | null;
  profile_path: string | null;
  episode_count: number | null;
}

export interface TvSimilar {
  id: number;
  name: string;
  poster_path: string | null;
  backdrop_path: string | null;
  year: number | null;
  original_language: string | null;
}

export interface TvShowDetails {
  id: number;
  name: string;
  original_name: string | null;
  overview: string;
  tagline: string | null;
  poster_path: string | null;
  backdrop_path: string | null;
  logo_path: string | null;
  first_air_year: number | null;
  last_air_year: number | null;
  status: string | null;
  in_production: boolean;
  type: string | null;
  original_language: string | null;
  genres: string[];
  networks: Array<{ id: number; name: string; logo_path: string | null }>;
  created_by: Array<{ id: number; name: string; profile_path: string | null }>;
  number_of_seasons: number;
  number_of_episodes: number;
  episode_runtime: number | null;
  certification: string | null;
  imdb_id: string | null;
  seasons: TvSeasonSummary[];
  next_episode: TvEpisodeRef | null;
  last_episode: TvEpisodeRef | null;
  cast: TvCastMember[];
  similar: TvSimilar[];
}

export interface TvEpisode {
  id: number;
  episode_number: number;
  name: string;
  overview: string;
  air_date: string | null;
  runtime: number | null;
  still_path: string | null;
  marker: "finale" | "mid_season" | null;
}

export interface TvSeasonDetails {
  season_number: number;
  name: string;
  overview: string;
  air_date: string | null;
  poster_path: string | null;
  episodes: TvEpisode[];
}

/* ── Fetchers (deduped, cached for the page's lifetime) ───────────────── */

const showCache = new Map<number, Promise<TvShowDetails>>();
const seasonCache = new Map<string, Promise<TvSeasonDetails>>();

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as T;
}

export function fetchTvShow(id: number): Promise<TvShowDetails> {
  let p = showCache.get(id);
  if (!p) {
    p = getJson<TvShowDetails>(`/api/tmdb/tv?id=${id}`);
    // A failure isn't cached: opening the show again retries.
    p.catch(() => showCache.delete(id));
    showCache.set(id, p);
  }
  return p;
}

export function fetchTvSeason(id: number, season: number): Promise<TvSeasonDetails> {
  const key = `${id}:${season}`;
  let p = seasonCache.get(key);
  if (!p) {
    p = getJson<TvSeasonDetails>(`/api/tmdb/tv/season?id=${id}&season=${season}`);
    p.catch(() => seasonCache.delete(key));
    seasonCache.set(key, p);
  }
  return p;
}

export const tmdbTvUrl = (id: number) => `https://www.themoviedb.org/tv/${id}`;

/* ── Setting: open shows in CineMatch (per device, off by default) ────── */

const PREF_KEY = "cm_shows_in_app";
const PREF_EVENT = "cinematch:shows_in_app";

export function readShowsInApp(): boolean {
  try {
    return localStorage.getItem(PREF_KEY) === "1";
  } catch {
    return false;
  }
}

export function setShowsInApp(on: boolean) {
  try {
    if (on) localStorage.setItem(PREF_KEY, "1");
    else localStorage.removeItem(PREF_KEY);
  } catch { /* private mode: lasts for this page only */ }
  try {
    window.dispatchEvent(new Event(PREF_EVENT));
  } catch { /* SSR */ }
}

function subscribePref(cb: () => void) {
  const onStorage = (e: StorageEvent) => {
    if (e.key === PREF_KEY) cb();
  };
  window.addEventListener(PREF_EVENT, cb);
  window.addEventListener("storage", onStorage);
  return () => {
    window.removeEventListener(PREF_EVENT, cb);
    window.removeEventListener("storage", onStorage);
  };
}

export function useShowsInApp(): boolean {
  return useSyncExternalStore(subscribePref, readShowsInApp, () => false);
}

/* ── The open show (one viewer for the whole app) ─────────────────────── */

/** What a caller already knows, so the page can paint before details load. */
export interface ShowSeed {
  id: number;
  name?: string;
  poster_path?: string | null;
  backdrop_path?: string | null;
  year?: number | string | null;
}

let current: ShowSeed | null = null;
const listeners = new Set<() => void>();

function emit() {
  listeners.forEach((l) => l());
}

export function openShow(seed: ShowSeed) {
  current = seed;
  emit();
}

export function closeShow() {
  current = null;
  emit();
}

function subscribeShow(cb: () => void) {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}

export function useOpenShow(): ShowSeed | null {
  return useSyncExternalStore(subscribeShow, () => current, () => null);
}

/**
 * Open a show the way the user chose: in CineMatch, or on TMDB in a new tab.
 * For places that used `window.open` on a click.
 */
export function openShowOrTmdb(seed: ShowSeed) {
  if (readShowsInApp()) openShow(seed);
  else window.open(tmdbTvUrl(seed.id), "_blank", "noopener,noreferrer");
}

/**
 * Props for an `<a>` to a show: a real TMDB link (new tab, works without JS
 * and for middle-click), intercepted into the in-app page when the setting
 * is on. Read at click time, so toggling the setting applies immediately.
 */
export function showLinkProps(seed: ShowSeed) {
  return {
    href: tmdbTvUrl(seed.id),
    target: "_blank",
    rel: "noopener noreferrer",
    onClick: (e: MouseEvent<HTMLElement>) => {
      if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
      if (!readShowsInApp()) return;
      e.preventDefault();
      openShow(seed);
    },
  };
}
