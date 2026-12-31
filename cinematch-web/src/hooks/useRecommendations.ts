"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  apiMultiRecommendations,
  apiRecommendationAction,
  apiAnalyticsSwipe,
  apiTrendingHero,
  apiGetHistory,
  apiCrossLanguage,
  apiSimilarMovies,
  readHistoryCache,
  writeHistoryCache,
  invalidateHistoryCache,
  isSessionExpiredError,
  languageLabel,
  prefetchPosters,
  prefetchPostersWithin,
  type HistoryItem,
  type MultiBucketResponse,
  type Recommendation,
  type RecommendationPreferences,
  type TrendingHeroResponse,
  type UserSession,
} from "@/lib/api";
import { preferencesFromProfile, recommendationId } from "@/domain/types/movie";
import { anchorRailLanguages, blendAnchorMatches, crossLanguageTargets, pickAnchors, type TasteAnchor } from "@/lib/taste";
import type { Collection } from "@/components/dashboard/CollectionOverlay";
import type { DetailMovie } from "@/components/modals/MovieDetailModal";

export type RecommendationAction = "love" | "like" | "dislike" | "remove" | "watchlist" | "skip" | "remove_rating" | "remove_watchlist" | "not_watched";
type StackId = "hollywood" | "matched" | "other" | string;

/** The gated pools' own floor (`_CROSSLANG_MIN_RATING` / `_CROSSLANG_MIN_VOTES`):
 *  a 6.3 from a few hundred votes is not a verdict yet. */
const ANCHOR_MIN_IMDB = 6.3;
const ANCHOR_MIN_VOTES = 1000;

/** "Because you liked {anchor}" rail source: titles similar to one the user rated up. */
export interface AnchorRail {
  anchor: TasteAnchor;
  movies: Recommendation[];
}

/** "If you loved {anchor}" across the user's other languages: per language,
 *  the films closest to the anchor. */
export interface CrossLanguageRail {
  anchor: TasteAnchor;
  byLanguage: Record<string, Recommendation[]>;
}

export interface Stack {
  id: StackId;
  label: string;
  subtitle: string;
  movies: Recommendation[];
  byLanguage?: Record<string, Recommendation[]>;
}

type StackCache = Record<StackId, Recommendation[]>;
const EMPTY_CACHE = (): StackCache => ({ hollywood: [], matched: [], other: [] });

const RECS_CACHE_KEY = "cinematch_recs_cache";
const RECS_CACHE_TTL_MS = 10 * 60 * 1000;

interface RecsCache {
  stacks: Stack[];
  movies: Recommendation[];
  bucketCache: StackCache;
  seenIds: number[];
  displayedIds: number[];
  ts: number;
}

const BUCKET_DISPLAY = 150;
const BUCKET_FETCH = 150;
const CACHE_REFETCH_THRESHOLD = 20;

function bucketFetchK(preferences: RecommendationPreferences): number {
  const langs = preferences.languages ?? [];
  const regionalCount = langs.filter((l) => l && l.toLowerCase() !== "en").length;
  const includesEn = regionalCount === 0 || langs.some((l) => l.toLowerCase() === "en");
  const buckets = regionalCount + (includesEn ? 1 : 0);
  if (buckets <= 3) return BUCKET_FETCH;
  return Math.max(60, Math.min(BUCKET_FETCH, Math.ceil(450 / buckets)));
}

// Writes are coalesced and flushed when the main thread is idle. The payload
// is ~450 movies with overviews (hundreds of KB of JSON); serialising it
// synchronously on every like/watchlist tap showed up directly in INP.
const pendingRecsWrites = new Map<string, RecsCache>();
let recsFlushScheduled = false;

function flushRecsWrites() {
  recsFlushScheduled = false;
  for (const [userId, data] of pendingRecsWrites) {
    try {
      localStorage.setItem(`${RECS_CACHE_KEY}_${userId}`, JSON.stringify(data));
    } catch { /* localStorage full */ }
  }
  pendingRecsWrites.clear();
}

function readRecsCache(userId: string): RecsCache | null {
  if (typeof window === "undefined") return null;
  // A write still waiting for idle time is the freshest copy.
  const pending = pendingRecsWrites.get(userId);
  if (pending) return Date.now() - pending.ts > RECS_CACHE_TTL_MS ? null : pending;
  try {
    const raw = localStorage.getItem(`${RECS_CACHE_KEY}_${userId}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as RecsCache;
    if (!parsed || !Array.isArray(parsed.stacks) || Date.now() - parsed.ts > RECS_CACHE_TTL_MS) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

function writeRecsCache(userId: string, data: Omit<RecsCache, "ts">) {
  if (typeof window === "undefined") return;
  pendingRecsWrites.set(userId, { ...data, ts: Date.now() });
  if (recsFlushScheduled) return;
  recsFlushScheduled = true;
  if (typeof window.requestIdleCallback === "function") {
    window.requestIdleCallback(flushRecsWrites, { timeout: 2000 });
  } else {
    setTimeout(flushRecsWrites, 300);
  }
}

function partitionFromBuckets(
  resp: MultiBucketResponse,
  preferences: RecommendationPreferences
): { stacks: Stack[]; allMovies: Recommendation[] } {
  const { english, regional, global: globalMovies } = resp.buckets;

  const regionalEntries = Object.entries(regional).filter(
    ([key]) => key !== "_merged"
  );
  const hasRegional = regionalEntries.some(([, arr]) => arr.length > 0);

  const regionalMerged: Recommendation[] = [];
  const seenRegional = new Set<number>();
  if (hasRegional) {
    const buckets = regionalEntries.map(([, arr]) => [...arr]);
    const cursors = buckets.map(() => 0);
    let added = true;
    while (added) {
      added = false;
      for (let i = 0; i < buckets.length; i++) {
        if (cursors[i] < buckets[i].length) {
          const m = buckets[i][cursors[i]];
          cursors[i]++;
          added = true;
          if (!seenRegional.has(recommendationId(m))) {
            seenRegional.add(recommendationId(m));
            regionalMerged.push(m);
          }
        }
      }
    }
  }

  const selectedNonEnglish = (preferences.languages || [])
    .filter((l) => l && l.toLowerCase() !== "en");

  const matchedLabel = selectedNonEnglish.length > 0
    ? selectedNonEnglish.map((lang) => languageLabel(lang)).join(", ")
    : regionalEntries.map(([lang]) => languageLabel(lang)).join(", ");

  const result: Stack[] = [];

  if (hasRegional || (regional._merged && regional._merged.length > 0)) {
    const movies = hasRegional ? regionalMerged : (regional._merged || []);
    const byLanguage: Record<string, Recommendation[]> = {};
    for (const [lang, arr] of regionalEntries) {
      if (arr && arr.length > 0) {
        byLanguage[lang] = arr;
      }
    }
    result.push({
      id: "matched",
      label: matchedLabel ? `${matchedLabel} Cinema` : "Regional Favorites",
      subtitle: "",
      movies,
      byLanguage,
    });
  }

  if ((english || []).length > 0) {
    result.push({
      id: "hollywood",
      label: "Hollywood",
      subtitle: "",
      movies: english || [],
    });
  }

  if ((globalMovies || []).length > 0) {
    result.push({
      id: "other",
      label: "Global Cinema",
      subtitle: "",
      movies: globalMovies || [],
    });
  }

  const allSeen = new Set<number>();
  const allMovies: Recommendation[] = [];
  for (const m of [
    ...(hasRegional ? regionalMerged : (regional._merged || [])),
    ...(english || []),
    ...(globalMovies || []),
  ]) {
    if (!allSeen.has(recommendationId(m))) {
      allSeen.add(recommendationId(m));
      allMovies.push(m);
    }
  }

  return { stacks: result, allMovies };
}

export function useRecommendations(
  session: UserSession,
  onSessionUpdate: (s: UserSession) => void,
  onLogout: () => void
) {
  const [initialCache] = useState(() => readRecsCache(session.user_id));
  const hadCache = initialCache !== null;

  const [stacks, setStacks] = useState<Stack[]>(() => initialCache?.stacks ?? []);
  const [movies, setMovies] = useState<Recommendation[]>(() => initialCache?.movies ?? []);
  const [loading, setLoading] = useState(!hadCache);
  const [initialLoad, setInitialLoad] = useState(!hadCache);
  const [isUpdating, setIsUpdating] = useState(false);

  const [preferences, setPreferences] = useState<RecommendationPreferences>(
    () => preferencesFromProfile(session.profile)
  );

  const [trendingHero, setTrendingHero] = useState<TrendingHeroResponse | null>(null);

  const actionCountRef = useRef({ positive: 0, negative: 0, total: 0 });
  const countedActionsRef = useRef<Set<number>>(new Set());

  // Track permanently rated IDs so they are never forgotten or wiped on reset.
  // Exclude 'not_watched' items so they remain eligible for future recommendations if they match taste.
  const [initialRatedIds] = useState<Set<number>>(() => {
    const fromHistory = typeof window !== "undefined" && session?.session_id ? readHistoryCache(session.session_id) : null;
    const historyIds = fromHistory
      ? fromHistory.filter((h) => h.rating !== "not_watched").map((h) => Number(h.tmdb_id)).filter(Boolean)
      : [];
    return new Set(historyIds);
  });
  const ratedIdsRef = useRef<Set<number>>(new Set(initialRatedIds));
  const [history, setHistory] = useState<HistoryItem[]>(() =>
    typeof window !== "undefined" && session?.session_id
      ? readHistoryCache<HistoryItem>(session.session_id) ?? []
      : []
  );
  // A title rated up during this visit becomes the first "Because you liked"
  // anchor — but only once the user steps away (tab hidden / leaves the
  // page). Swapping a rail under the cursor right after a like was jarring.
  const pendingAnchorRef = useRef<TasteAnchor | null>(null);
  const [liveAnchor, setLiveAnchor] = useState<TasteAnchor | null>(null);
  const [anchorRails, setAnchorRails] = useState<AnchorRail[]>([]);
  const [crossLanguageRail, setCrossLanguageRail] = useState<CrossLanguageRail | null>(null);

  const [initialSeenIds] = useState<Set<number>>(() => {
    const set = new Set<number>((initialCache?.seenIds ?? []).map(Number));
    initialRatedIds.forEach((id) => set.add(id));
    return set;
  });

  const seenIdsRef = useRef<Set<number>>(new Set(initialSeenIds));
  const [seenMovieIds, setSeenMovieIds] = useState<Set<number>>(() => new Set(initialSeenIds));

  const displayedIdsRef = useRef<Set<number>>(new Set(initialCache?.displayedIds ?? []));
  const bucketCacheRef = useRef<StackCache>(initialCache?.bucketCache ?? EMPTY_CACHE());

  const stacksRef = useRef<Stack[]>(initialCache?.stacks ?? []);
  const moviesRef = useRef<Recommendation[]>(initialCache?.movies ?? []);
  useEffect(() => { stacksRef.current = stacks; }, [stacks]);
  useEffect(() => { moviesRef.current = movies; }, [movies]);

  const applyFilters = useCallback((arr: Recommendation[], prefs: RecommendationPreferences): Recommendation[] => {
    if (!prefs.include_classics) {
      const modern = arr.filter((m) => {
        const y = typeof m.year === "number" ? m.year : parseInt(String(m.year ?? ""), 10);
        return isNaN(y) || y >= 2000;
      });
      if (modern.length > 0) return modern;
    }
    return arr;
  }, []);

  const applyBucketResponse = useCallback(
    (resp: MultiBucketResponse, prefs: RecommendationPreferences) => {
      const filterBucket = (arr: Recommendation[]) =>
        applyFilters(
          arr.filter((m) => !seenIdsRef.current.has(recommendationId(m))),
          prefs
        );

      const fEn = filterBucket(resp.buckets.english || []);
      const fGlob = filterBucket(resp.buckets.global || []);

      const regionalEntries = Object.entries(resp.buckets.regional || {}).filter(([k]) => k !== "_merged");
      const regionalByLangDisplay: Record<string, Recommendation[]> = {};
      const regionalMergedRaw: Recommendation[] = [];
      const seenRegRaw = new Set<number>();

      if (regionalEntries.length > 0) {
        for (const [lang, arr] of regionalEntries) {
          const filtered = filterBucket(arr || []);
          regionalByLangDisplay[lang] = filtered.slice(0, BUCKET_DISPLAY);
        }
        const buckets = Object.values(regionalByLangDisplay).map((arr) => [...arr]);
        const cursors = buckets.map(() => 0);
        let added = true;
        while (added) {
          added = false;
          for (let i = 0; i < buckets.length; i++) {
            if (cursors[i] < buckets[i].length) {
              const m = buckets[i][cursors[i]++];
              added = true;
              if (!seenRegRaw.has(recommendationId(m))) {
                seenRegRaw.add(recommendationId(m));
                regionalMergedRaw.push(m);
              }
            }
          }
        }
      }
      const displayReg = regionalMergedRaw;

      const displayEn = fEn.slice(0, BUCKET_DISPLAY);
      const displayGlob = fGlob.slice(0, BUCKET_DISPLAY);

      bucketCacheRef.current = {
        hollywood: fEn.slice(BUCKET_DISPLAY),
        matched: displayReg.slice(BUCKET_DISPLAY),
        other: fGlob.slice(BUCKET_DISPLAY),
      };

      const displayResp: MultiBucketResponse = {
        ...resp,
        buckets: {
          english: displayEn,
          regional: regionalEntries.length > 0 ? { ...regionalByLangDisplay, _merged: displayReg } : {},
          global: displayGlob,
        },
      };

      const { stacks: newStacks, allMovies } = partitionFromBuckets(displayResp, prefs);
      for (const m of allMovies) displayedIdsRef.current.add(recommendationId(m));
      setStacks(newStacks);
      setMovies(allMovies);
    },
    [applyFilters]
  );

  const silentRefreshInFlight = useRef(false);
  const silentRefreshToken = useRef(0);

  const silentRefresh = useCallback(async (
    prefs: RecommendationPreferences,
    { force = false }: { force?: boolean } = {}
  ) => {
    if (silentRefreshInFlight.current) return;
    silentRefreshInFlight.current = true;
    silentRefreshToken.current += 1;
    const myToken = silentRefreshToken.current;
    if (!session?.session_id) return;
    try {
      const resp = await apiMultiRecommendations(session.session_id, {
        languages: prefs.languages,
        genres: prefs.genres,
        age_group: prefs.age_group,
        region: prefs.region,
        include_classics: prefs.include_classics,
        semantic_index: prefs.semantic_index,
        per_bucket_k: bucketFetchK(prefs),
      }, { force });

      if (myToken !== silentRefreshToken.current) return;

      const totalMovies = [
        ...(resp.buckets.english || []),
        ...Object.values(resp.buckets.regional || {}).flat(),
        ...(resp.buckets.global || []),
      ];
      const hasUnseen = totalMovies.some(
        (m) => !seenIdsRef.current.has(recommendationId(m))
      );
      if (!hasUnseen && totalMovies.length > 0) {
        seenIdsRef.current = new Set(ratedIdsRef.current);
        setSeenMovieIds(new Set(ratedIdsRef.current));
        actionCountRef.current = { positive: 0, negative: 0, total: 0 }; countedActionsRef.current = new Set();
      }

      await prefetchPosters(totalMovies);
      if (myToken !== silentRefreshToken.current) return;
      applyBucketResponse(resp, prefs);
      if (resp.session) onSessionUpdate(resp.session);
    } catch (err) {
      if (isSessionExpiredError(err)) {
        onLogout();
        return;
      }
      console.error("[silentRefresh] Failed:", err);
    } finally {
      silentRefreshInFlight.current = false;
    }
  }, [applyBucketResponse, onLogout, onSessionUpdate, session.session_id]);

  const revalTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (revalTimerRef.current) {
        clearTimeout(revalTimerRef.current);
        revalTimerRef.current = null;
      }
    };
  }, []);

  const generateTokenRef = useRef(0);
  const generate = useCallback(
    async (
      nextPreferences: RecommendationPreferences = preferences,
      { autoRerun = false }: { autoRerun?: boolean } = {}
    ) => {
      if (revalTimerRef.current) {
        clearTimeout(revalTimerRef.current);
        revalTimerRef.current = null;
      }
      const myToken = ++generateTokenRef.current;
      if (autoRerun) {
        setIsUpdating(true);
      } else {
        setLoading(true);
        setStacks([]);
        setMovies([]);
        bucketCacheRef.current = EMPTY_CACHE();
        seenIdsRef.current = new Set(ratedIdsRef.current);
        setSeenMovieIds(new Set(ratedIdsRef.current));
        displayedIdsRef.current = new Set();
        actionCountRef.current = { positive: 0, negative: 0, total: 0 }; countedActionsRef.current = new Set();
      }
      if (!session?.session_id) return;
      try {
        const excludeIds = autoRerun
          ? Array.from(displayedIdsRef.current)
          : undefined;
        const resp = await apiMultiRecommendations(session.session_id, {
          languages: nextPreferences.languages,
          genres: nextPreferences.genres,
          age_group: nextPreferences.age_group,
          region: nextPreferences.region,
          include_classics: nextPreferences.include_classics,
          semantic_index: nextPreferences.semantic_index,
          per_bucket_k: bucketFetchK(nextPreferences),
          exclude_ids: excludeIds,
        });

        const allMovies = [
          ...(resp.buckets.english || []),
          ...Object.values(resp.buckets.regional || {}).flat(),
          ...(resp.buckets.global || []),
        ];
        // Bounded: the user is staring at a skeleton here. Posters that miss
        // the budget resolve in place on their cards.
        await prefetchPostersWithin(allMovies, 700);

        if (myToken !== generateTokenRef.current) return;

        if (autoRerun) {
          const filterFresh = (arr: Recommendation[]) =>
            applyFilters(
              arr.filter((m) => !seenIdsRef.current.has(recommendationId(m))),
              nextPreferences
            );

          const newEn = filterFresh(resp.buckets.english || []);
          const newGlob = filterFresh(resp.buckets.global || []);
          const regionalEntries = Object.entries(resp.buckets.regional || {});
          const regionalMerged: Recommendation[] = [];
          if (regionalEntries.length > 0) {
            const buckets = regionalEntries.map(([, arr]) => [...(arr || [])]);
            const cursors = buckets.map(() => 0);
            let added = true;
            while (added) {
              added = false;
              for (let i = 0; i < buckets.length; i++) {
                if (cursors[i] < buckets[i].length) {
                  regionalMerged.push(buckets[i][cursors[i]++]);
                  added = true;
                }
              }
            }
          }
          const newReg = filterFresh(regionalMerged);
          bucketCacheRef.current = {
            hollywood: newEn,
            matched: newReg,
            other: newGlob,
          };

          writeRecsCache(session.user_id, {
            stacks: stacksRef.current,
            movies: moviesRef.current,
            bucketCache: bucketCacheRef.current,
            seenIds: Array.from(seenIdsRef.current),
            displayedIds: Array.from(displayedIdsRef.current),
          });

          if (resp.session) onSessionUpdate(resp.session);
        } else {
          applyBucketResponse(resp, nextPreferences);
          if (resp.session) onSessionUpdate(resp.session);
          if (resp.needs_revalidation) {
            revalTimerRef.current = setTimeout(() => {
              void silentRefresh(nextPreferences, { force: true });
            }, 1500);
          }
        }
      } catch (err) {
        if (isSessionExpiredError(err)) {
          onLogout();
          return;
        }
        console.error(err);
        const msg = err instanceof Error ? err.message : "";
        if (
          (err && typeof err === "object" && "isServerSleeping" in err) ||
          msg.includes("500") ||
          msg.includes("ServerSleeping") ||
          msg.includes("exceeded") ||
          msg.includes("SERVER_SLEEPING")
        ) {
          // keep dashboard state + existing movies visible so the
          // RecommendationsView empty-state retry stays reachable instead of
          // hard-navigating to /500 (which previously destroyed all state).
          if (typeof window !== "undefined") {
            try {
              window.dispatchEvent(new CustomEvent("cinematch:server_sleeping"));
            } catch { /* ignore */ }
          }
        }
      } finally {
        if (myToken === generateTokenRef.current) {
          setLoading(false);
          setIsUpdating(false);
        }
      }
    },
    [
      applyBucketResponse,
      applyFilters,
      onLogout,
      onSessionUpdate,
      preferences,
      session.session_id,
      session.user_id,
      silentRefresh,
    ]
  );

  useEffect(() => {
    if (!initialLoad) return;
    const t = setTimeout(() => {
      void generate(preferences);
      setInitialLoad(false);
    }, 0);
    return () => clearTimeout(t);
  }, [generate, initialLoad, preferences]);

  // Keep navigation cache in sync with optimistic stack updates
  useEffect(() => {
    if (stacks.length === 0) return;
    writeRecsCache(session.user_id, {
      stacks,
      movies,
      bucketCache: bucketCacheRef.current,
      seenIds: Array.from(seenIdsRef.current),
      displayedIds: Array.from(displayedIdsRef.current),
    });
  }, [stacks, movies, session.user_id]);

  const handleAction = useCallback(
    async (movie: Recommendation | DetailMovie, action: RecommendationAction) => {
      const rawId = "tmdb_id" in movie && movie.tmdb_id ? movie.tmdb_id : movie.id;
      const tmdbId = Number(rawId);

      if (action !== "not_watched" && action !== "skip") {
        ratedIdsRef.current.add(tmdbId);
      }
      if (action === "love" || action === "like") {
        const y = typeof movie.year === "number" ? movie.year : parseInt(String(movie.year ?? ""), 10);
        pendingAnchorRef.current = {
          tmdbId,
          title: movie.title,
          year: Number.isFinite(y) ? y : undefined,
          language: movie.original_language ?? undefined,
          genre: ("primary_genre" in movie ? movie.primary_genre : undefined) ?? movie.genres?.[0],
        };
      }
      seenIdsRef.current.add(tmdbId);
      setSeenMovieIds((prev) => {
        const next = new Set(prev);
        next.add(tmdbId);
        return next;
      });

      // Remove from trendingHero immediately so hero rotates to next fresh title
      setTrendingHero((prev) => {
        if (!prev) return null;
        return {
          ...prev,
          results: prev.results.filter((m) => Number(recommendationId(m)) !== tmdbId),
        };
      });

      setMovies((prev) => prev.filter((m) => Number(recommendationId(m)) !== tmdbId));
      let targetStackId: StackId | null = null;

      // Purge rated item from bucket cache so it cannot be popped back into stacks
      Object.keys(bucketCacheRef.current).forEach((key) => {
        const k = key as StackId;
        if (bucketCacheRef.current[k]) {
          bucketCacheRef.current[k] = bucketCacheRef.current[k].filter(
            (m) => Number(recommendationId(m)) !== tmdbId
          );
        }
      });

      setStacks((prev) =>
        prev.map((s) => {
          const inThis = s.movies.some((m) => Number(recommendationId(m)) === tmdbId);
          if (!inThis) return s;
          targetStackId = s.id as StackId;
          const remaining = s.movies.filter((m) => Number(recommendationId(m)) !== tmdbId);
          const cache = bucketCacheRef.current[s.id as StackId];
          const needed = BUCKET_DISPLAY - remaining.length;
          const toAdd = needed > 0 && cache && cache.length > 0 ? cache.splice(0, needed) : [];
          return { ...s, movies: [...remaining, ...toAdd] };
        })
      );

      const counted = countedActionsRef.current;
      const isUntoggle = action === "remove_rating" || action === "remove_watchlist";
      const isFirstForMovie = !counted.has(tmdbId) && !isUntoggle;
      if (isFirstForMovie) {
        counted.add(tmdbId);
        actionCountRef.current.total++;
        if (action === "love" || action === "like") actionCountRef.current.positive++;
        if (action === "dislike") actionCountRef.current.negative++;
        if (action === "remove" || action === "skip") actionCountRef.current.negative += 0.5;
      }

      const { positive, negative, total } = actionCountRef.current;
      const shouldAutoRerun = negative >= 30 || total >= 30 || positive >= 30;

      if (shouldAutoRerun) {
        actionCountRef.current = { positive: 0, negative: 0, total: 0 }; countedActionsRef.current = new Set();
        setIsUpdating(true);
        try {
          // On heavy rerun, we still use the full action endpoint to get the updated session
          // and rebuild the pool on the backend.
          const actionPromise = apiRecommendationAction(session.session_id, tmdbId, action)
            .then((result) => {
              invalidateHistoryCache(session.session_id);
              onSessionUpdate(result.session);
            })
            .catch((err) => {
              if (isSessionExpiredError(err)) { onLogout(); return; }
              console.error("Action during rerun failed:", err);
            });
          await generate(preferences, { autoRerun: true });
          await actionPromise;
        } catch (err) {
          if (isSessionExpiredError(err)) { onLogout(); return; }
          console.error("Taste profile update failed:", err);
          try { await generate(preferences, { autoRerun: true }); } catch { setIsUpdating(false); }
        }
        return;
      }

      // Normal path: lightweight swipe logging.
      apiAnalyticsSwipe(session.session_id, tmdbId, action)
        .then((result) => {
          invalidateHistoryCache(session.session_id);

          if (result.should_rerun) {
            void silentRefresh(preferences);
          }

          if (targetStackId) {
            const st = stacksRef.current.find(s => s.id === targetStackId);
            const cacheRemaining = bucketCacheRef.current[targetStackId]?.length || 0;
            if (st && st.movies.length < CACHE_REFETCH_THRESHOLD && cacheRemaining === 0) {
              void silentRefresh(preferences);
            }
          }
        })
        .catch((err: unknown) => {
          if (isSessionExpiredError(err)) { onLogout(); return; }
          console.error("Analytics swipe failed:", err);
        });
    },
    [generate, onLogout, onSessionUpdate, preferences, session.session_id, silentRefresh]
  );


  const appliedPrefsKeyRef = useRef<string>(JSON.stringify(preferences));
  useEffect(() => {
    const nextPrefs = preferencesFromProfile(session.profile);
    const nextKey = JSON.stringify(nextPrefs);
    if (nextKey === appliedPrefsKeyRef.current) return;
    appliedPrefsKeyRef.current = nextKey;
    setPreferences(nextPrefs);
    void generate(nextPrefs);
  }, [session.profile, generate]);

  useEffect(() => {
    if (!session?.session_id) return;
    let cancelled = false;
    apiGetHistory(session.session_id)
      .then((history) => {
        if (cancelled || !Array.isArray(history)) return;
        writeHistoryCache(session.session_id, history);
        setHistory(history);
        const ratedHistory = history.filter((h) => h.rating !== "not_watched");
        const ids = ratedHistory.map((h) => Number(h.tmdb_id)).filter(Boolean);
        if (ids.length === 0) return;
        for (const id of ids) {
          ratedIdsRef.current.add(id);
          seenIdsRef.current.add(id);
        }
        setSeenMovieIds((prev) => {
          const next = new Set(prev);
          for (const id of ids) next.add(id);
          return next;
        });
        setTrendingHero((prev) => {
          if (!prev) return null;
          const idSet = new Set(ids);
          return {
            ...prev,
            results: prev.results.filter((m) => !idSet.has(Number(recommendationId(m)))),
          };
        });
      })
      .catch(() => { });
    return () => {
      cancelled = true;
    };
  }, [session?.session_id]);

  useEffect(() => {
    if (!preferences.languages) return;
    let cancelled = false;
    apiTrendingHero(preferences.languages, preferences.genres, preferences.region)
      .then((data) => {
        if (!cancelled) {
          const filteredResults = (data.results ?? []).filter(
            (m) => !seenIdsRef.current.has(Number(recommendationId(m)))
          );
          setTrendingHero({ ...data, results: filteredResults });
        }
      });
    return () => { cancelled = true; };
  }, [preferences.languages, preferences.genres, preferences.region]);

  // Apply the pending anchor when the page is hidden, so the rails are
  // already updated when the user comes back. Leaving the dashboard
  // unmounts this hook; the next visit rebuilds anchors from fresh history.
  useEffect(() => {
    const onVis = () => {
      if (document.visibilityState !== "hidden") return;
      const pending = pendingAnchorRef.current;
      if (pending) setLiveAnchor((prev) => (prev?.tmdbId === pending.tmdbId ? prev : pending));
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);

  // Own-language titles first: these rails are filled from the preferred
  // languages only (the cross-language rail below bridges the others).
  const anchors = useMemo(
    () => pickAnchors(history, liveAnchor, 2, preferences.languages ?? []),
    [history, liveAnchor, preferences.languages]
  );

  useEffect(() => {
    if (!session?.session_id || anchors.length === 0) return;
    let cancelled = false;
    const langs = (preferences.languages ?? []).filter(Boolean);
    const classicsOn = !!preferences.include_classics;
    // Matches come from the backend's quality-gated language pools (IMDb 6.3+).
    // The older similar-titles search is only the fallback for an anchor the
    // pools can't place, and keeps only titles at that bar (rating and votes):
    // its relaxed tiers reach down to 5.0 with no vote floor.
    const loadRail = async (a: TasteAnchor): Promise<Recommendation[]> => {
      const railLangs = anchorRailLanguages(a, langs);
      if (railLangs.length) {
        const byLanguage = await apiCrossLanguage(a.tmdbId, railLangs, 16, classicsOn, true);
        const blended = blendAnchorMatches(byLanguage, a.language ?? "");
        if (blended.length) return blended;
      }
      const similar = await apiSimilarMovies(a.tmdbId, session.session_id, 30, {
        title: a.title,
        year: a.year,
        lang: a.language,
        genres: a.genre ? [a.genre] : undefined,
        // Keep anchor rails inside the user's languages (dashboard rule:
        // only the World rail may source outside them).
        preferredLanguages: langs.length ? langs : undefined,
        selectedLanguagesOnly: langs.length > 0,
      });
      return similar.filter((m) => (m.imdb_rating ?? 0) >= ANCHOR_MIN_IMDB && (m.imdb_votes ?? 0) >= ANCHOR_MIN_VOTES);
    };
    Promise.all(
      anchors.map((a) =>
        loadRail(a)
          .then((movies) => ({ anchor: a, movies }))
          .catch(() => ({ anchor: a, movies: [] as Recommendation[] }))
      )
    ).then((rails) => {
      if (!cancelled) setAnchorRails(rails.filter((r) => r.movies.length > 0));
    });
    return () => { cancelled = true; };
  }, [anchors, preferences.languages, preferences.include_classics, session.session_id]);

  // One rated title, bridged into the user's other preferred languages.
  // Prefers a title not already anchoring a "Because you liked" rail.
  const crossAnchors = useMemo(() => pickAnchors(history, liveAnchor, 6), [history, liveAnchor]);
  const crossTarget = useMemo(() => {
    const langs = (preferences.languages ?? []).filter(Boolean);
    const usable = crossAnchors.filter((a) => crossLanguageTargets(a, langs).length > 0);
    const anchor = usable.find((a) => !anchors.some((b) => b.tmdbId === a.tmdbId)) ?? usable[0];
    return anchor ? { anchor, languages: crossLanguageTargets(anchor, langs) } : null;
  }, [crossAnchors, anchors, preferences.languages]);
  const classics = !!preferences.include_classics;
  useEffect(() => {
    if (!crossTarget) return;
    let cancelled = false;
    apiCrossLanguage(crossTarget.anchor.tmdbId, crossTarget.languages, 8, classics).then((byLanguage) => {
      if (!cancelled) setCrossLanguageRail({ anchor: crossTarget.anchor, byLanguage });
    });
    return () => { cancelled = true; };
  }, [crossTarget, classics]);
  // A rail fetched for an earlier anchor never shows under a new one.
  const currentCrossRail =
    crossTarget && crossLanguageRail?.anchor.tmdbId === crossTarget.anchor.tmdbId ? crossLanguageRail : null;

  const loadMoreForCollection = useCallback(
    async (col: Collection): Promise<Recommendation[] | null> => {
      if (!session?.session_id) return null;
      const existing = new Set(col.movies.map(recommendationId));
      const take = (pool: Recommendation[], n: number) => {
        const out: Recommendation[] = [];
        while (pool.length && out.length < n) {
          const m = pool.shift()!;
          if (!existing.has(recommendationId(m)) &&
            !seenIdsRef.current.has(recommendationId(m))) out.push(m);
        }
        return out;
      };
      const preferred = (preferences.languages ?? []).length === 0 ||
        (preferences.languages ?? []).some((l) => l.toLowerCase() === "en");
      const keys: StackId[] =
        col.id === "hollywood" ? ["hollywood"]
          : col.id === "world" ? ["other"]
            : col.id === "matched" || col.id.startsWith("matched-") ? ["matched"]
              : preferred ? ["matched", "hollywood"] : ["matched"];

      const batch: Recommendation[] = [];
      for (const k of keys) {
        const cache = bucketCacheRef.current[k];
        if (cache?.length) batch.push(...take(cache, 40 - batch.length));
        if (batch.length >= 30) break;
      }
      if (batch.length >= 10) return batch;

      const exclude = new Set<number>([
        ...col.movies.map(recommendationId),
        ...displayedIdsRef.current,
      ]);
      try {
        const resp = await apiMultiRecommendations(session.session_id, {
          languages: preferences.languages,
          genres: preferences.genres,
          age_group: preferences.age_group,
          region: preferences.region,
          include_classics: preferences.include_classics,
          semantic_index: preferences.semantic_index,
          per_bucket_k: bucketFetchK(preferences),
          exclude_ids: Array.from(exclude),
        });
        const pools: Recommendation[][] = [];
        if (keys.includes("matched"))
          pools.push(Object.entries(resp.buckets.regional)
            .filter(([k]) => k !== "_merged").flatMap(([, v]) => v));
        if (keys.includes("hollywood")) pools.push(resp.buckets.english || []);
        if (keys.includes("other")) pools.push(resp.buckets.global || []);
        for (const pool of pools) batch.push(...take([...pool], 40 - batch.length));
        for (const m of batch) displayedIdsRef.current.add(recommendationId(m));
        return batch.length ? batch : null;
      } catch {
        return null;
      }
    },
    [session.session_id, preferences]
  );

  return {
    stacks,
    movies,
    loading,
    initialLoad,
    isUpdating,
    preferences,
    trendingHero,
    seenMovieIds,
    history,
    anchorRails,
    crossLanguageRail: currentCrossRail,
    handleAction,
    loadMoreForCollection,
    refresh: () => void generate(preferences),
  };
}
