/**
 * TVmaze client for /api/tvmaze/next: the next episode of one show, looked
 * up by its IMDb id (or TheTVDB id) from TMDB's external ids. Two requests
 * per show (lookup, next episode), each kept in Next's cache for an hour.
 * TVmaze allows 20 requests per 10 s per IP: a 429 pauses calls for 10 s,
 * and cached answers are still served. TVMAZE_DISABLED=1 turns it off.
 * Only the public show ids go upstream.
 */
import { unstable_cache } from "next/cache";

import { readTvmazeEpisode, type TvmazeNext } from "@/lib/tvmaze-core";

const TTL_S = 60 * 60;
const TIMEOUT_MS = 5000;

let pausedUntil = 0;

class UpstreamError extends Error {}

/** 404 → null (no such show); anything unusable throws (never cached). */
const cachedTvmaze = unstable_cache(
  async (path: string): Promise<unknown> => {
    if (Date.now() < pausedUntil) throw new UpstreamError("TVmaze paused");
    let res: Response;
    try {
      res = await fetch(`https://api.tvmaze.com${path}`, {
        headers: { Accept: "application/json" },
        cache: "no-store",
        redirect: "follow",
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
    } catch (err) {
      throw new UpstreamError(String(err));
    }
    if (res.status === 404) return null;
    if (res.status === 429) pausedUntil = Date.now() + 10_000;
    if (!res.ok) throw new UpstreamError(`TVmaze ${res.status}`);
    return res.json();
  },
  ["tvmaze"],
  { revalidate: TTL_S }
);

interface RawShow {
  id?: unknown;
  url?: unknown;
  status?: unknown;
  schedule?: { days?: unknown };
  _links?: { nextepisode?: { href?: unknown } };
}

export interface TvmazeLookup {
  next: TvmazeNext | null;
  ok: boolean;
}

export async function getTvmazeNext(ids: { imdb: string | null; tvdb: number | null }): Promise<TvmazeLookup> {
  if (process.env.TVMAZE_DISABLED === "1") return { next: null, ok: true };
  try {
    let show: RawShow | null = null;
    if (ids.imdb) show = (await cachedTvmaze(`/lookup/shows?imdb=${ids.imdb}`)) as RawShow | null;
    if (!show && ids.tvdb) show = (await cachedTvmaze(`/lookup/shows?thetvdb=${ids.tvdb}`)) as RawShow | null;
    if (!show || typeof show.id !== "number" || show.status === "Ended") return { next: null, ok: true };
    const href = show._links?.nextepisode?.href;
    const m = typeof href === "string" ? href.match(/^https?:\/\/api\.tvmaze\.com(\/episodes\/\d+)$/) : null;
    if (!m) return { next: null, ok: true };
    const ep = await cachedTvmaze(m[1]);
    return { next: readTvmazeEpisode(ep as Parameters<typeof readTvmazeEpisode>[0], show.schedule?.days, show.url), ok: true };
  } catch {
    return { next: null, ok: false };
  }
}
