/**
 * Exact air times for shows that aren't anime (anime get AniList's), from
 * TVmaze (/api/tvmaze/next). The contract and every decision, free of
 * network and React code. No data beats wrong data: TVmaze's time is
 * shown only when it is clearly the episode TMDB expects next.
 */
import { weeklySlot, type NextEpisodeView } from "@/lib/anilist-core";

export interface TvmazeNext {
  season: number;
  number: number;
  name: string | null;
  /** The show's local air date ("2026-10-15"), as TVmaze lists it. */
  airdate: string;
  /** Seconds since the epoch. */
  airingAt: number;
  /** The show airs on one weekday. */
  weekly: boolean;
  /** TVmaze page, for attribution. */
  url: string | null;
}

export interface TvmazeNextResponse {
  next: TvmazeNext | null;
}

interface RawEpisode {
  season?: unknown;
  number?: unknown;
  name?: unknown;
  airdate?: unknown;
  airstamp?: unknown;
  type?: unknown;
}

/** A TVmaze episode we can trust, or null. */
export function readTvmazeEpisode(raw: RawEpisode | null, scheduleDays: unknown, url: unknown): TvmazeNext | null {
  if (!raw) return null;
  const season = raw.season;
  const number = raw.number;
  if (typeof season !== "number" || typeof number !== "number" || season < 1 || number < 1) return null;
  if (typeof raw.airdate !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(raw.airdate)) return null;
  if (typeof raw.airstamp !== "string") return null;
  const ms = Date.parse(raw.airstamp);
  if (!Number.isFinite(ms)) return null;
  const days = Array.isArray(scheduleDays) ? scheduleDays.filter((d) => typeof d === "string") : [];
  return {
    season,
    number,
    name: typeof raw.name === "string" && raw.name.trim() && !/^(Episode|TBA)\b/i.test(raw.name.trim()) ? raw.name.trim() : null,
    airdate: raw.airdate,
    airingAt: Math.round(ms / 1000),
    weekly: days.length === 1,
    url: typeof url === "string" && url.startsWith("https://www.tvmaze.com/") ? url : null,
  };
}

const DAY_MS = 86400 * 1000;

interface TmdbEpisodeRef {
  season_number: number;
  episode_number: number;
  air_date: string | null;
  name?: string | null;
}

/**
 * TVmaze's next episode as the show page's countdown block, or null to keep
 * TMDB's own "Next episode" block. It must be in the future and agree with
 * TMDB: the same S·E or the same air day (±1 for time zones) when TMDB lists
 * a next episode; later than TMDB's last aired one when it doesn't.
 */
export function tvmazeNextView(
  tm: TvmazeNext | null,
  tmdbNext: TmdbEpisodeRef | null,
  tmdbLast: TmdbEpisodeRef | null,
  nowSec: number
): NextEpisodeView | null {
  if (!tm || tm.airingAt <= nowSec) return null;
  const sameEpisode = (e: TmdbEpisodeRef) => e.season_number === tm.season && e.episode_number === tm.number;
  if (tmdbNext) {
    const tmdbDay = tmdbNext.air_date ? Date.parse(tmdbNext.air_date) : NaN;
    const tmDay = Date.parse(tm.airdate);
    const sameDay = Number.isFinite(tmdbDay) && Math.abs(tmdbDay - tmDay) <= DAY_MS;
    if (!sameEpisode(tmdbNext) && !sameDay) return null;
  } else if (tmdbLast) {
    const after = tm.season > tmdbLast.season_number || (tm.season === tmdbLast.season_number && tm.number > tmdbLast.episode_number);
    if (!after) return null;
  }
  // TMDB numbers the page's seasons, so its S·E wins when both agree on the day.
  const label = tmdbNext ? `S${tmdbNext.season_number} · E${tmdbNext.episode_number}` : `S${tm.season} · E${tm.number}`;
  return {
    label,
    name: tmdbNext?.name || tm.name,
    airingAt: tm.airingAt,
    later: [],
    weekly: tm.weekly ? weeklySlot([{ airingAt: tm.airingAt }, { airingAt: tm.airingAt + 7 * 86400 }]) : null,
  };
}
