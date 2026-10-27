/* ─── CineMatch API Client — FACADE ─────────────────────────────────────
 * Strict Layered Architecture:
 *   Presentation (app/components) → Domain (domain/*) → Data (data/*) → Infrastructure (infrastructure/*)
 *
 * This file is kept for backward compatibility (dozens of imports still use "@/lib/api").
 * New code SHOULD import from the layered modules directly:
 *   - Domain types:  "@/domain/types/movie" / "@/domain/types/search"
 *   - Domain config: "@/domain/config/appConfig" (SSOT for LANGUAGE_LABELS etc.)
 *   - Repositories:  "@/domain/repositories/MovieRepository" (ports)
 *   - Data adapters: "@/data/repositories/HttpMovieRepository" (adapters)
 *   - Infra:         "@/infrastructure/http/HttpClient", "@/infrastructure/storage/StorageService"
 *
 * SRP: This facade will be incrementally split — each section below has a single reason to change
 * and will be extracted to its own module (client/types/cache/endpoints). For now it delegates
 * to the new layered implementations where possible, re-exporting for compatibility.
 * ──────────────────────────────────────────────────────────── */

const API_BASE = "";
// 6s threshold — HuggingFace free-tier Spaces hibernate when inactive.
// If response time exceeds 5-7s, we abort early to prevent showing a broken/stuck dashboard.
const REQUEST_TIMEOUT_MS = 6_000;
const MAX_RETRIES = 0; // Don't hang user in retries when server is sleeping

export class ServerSleepingError extends Error {
  isServerSleeping = true;
  constructor(message = "Server is waking up from sleep mode. Please retry after 2 minutes.") {
    super(message);
    this.name = "ServerSleepingError";
  }
}

export class SessionExpiredError extends Error {
  isSessionExpired = true;
  constructor(message = "Your session has expired. Please sign in again.") {
    super(message);
    this.name = "SessionExpiredError";
    Object.setPrototypeOf(this, SessionExpiredError.prototype);
  }
}

/** Robust session-expired error checker matching typed errors, duck-typed properties, and error message patterns. */
export function isSessionExpiredError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const e = err as Record<string, unknown>;
  if (e.isSessionExpired === true) return true;
  if (typeof e.name === "string" && e.name === "SessionExpiredError") return true;
  const msg = typeof e.message === "string" ? e.message : "";
  return (
    /Session (not found|expired)/i.test(msg) ||
    /invalid session/i.test(msg) ||
    /401/.test(msg) ||
    /unauthorized/i.test(msg) ||
    /authentication token/i.test(msg)
  );
}

export interface RequestOptions extends RequestInit {
  retries?: number;
  retryDelay?: number;
  timeout?: number;
}

/* ─── Bounded same-origin fetch ─────────────────────────────────────────
 * P1: several TMDB/IMDb/search helpers used bare fetch() with no timeout —
 * a hung edge route hung the UI forever, and failures surfaced as confusing
 * "no results". Same-origin cookies are sent automatically (default
 * credentials mode), so auth keeps working. Returns the Response; callers
 * keep their existing ok/data handling. Timeout defaults to 10s.
 * ─────────────────────────────────────────────────────────────────────── */
export async function fetchSameOrigin(
  path: string,
  init?: RequestInit,
  timeoutMs = 10_000
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(path, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timeoutId);
  }
}

async function request<T>(
  path: string,
  options?: RequestOptions
): Promise<T> {
  const url = `${API_BASE}${path}`;
  const maxRetries = options?.retries ?? MAX_RETRIES;
  const timeoutMs = options?.timeout ?? REQUEST_TIMEOUT_MS;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

    try {
      // Strip the client-only tuning keys before spreading into fetch().
      const fetchOptions: RequestOptions = { ...(options ?? {}) };
      delete fetchOptions.retries;
      delete fetchOptions.retryDelay;
      delete fetchOptions.timeout;
      const res = await fetch(url, {
        headers: { "Content-Type": "application/json" },
        ...fetchOptions,
        signal: controller.signal,
      });
      clearTimeout(timeoutId);

      if (res.status === 500 || res.status === 502 || res.status === 503 || res.status === 504) {
        if (attempt < maxRetries) {
          await new Promise((r) => setTimeout(r, options?.retryDelay ?? 2000));
          continue;
        }
        throw new ServerSleepingError();
      }

      if (!res.ok) {
        const text = await res.text();
        if (text.includes("SERVER_SLEEPING") || text.includes("Upstream unavailable")) {
          if (attempt < maxRetries) {
            await new Promise((r) => setTimeout(r, options?.retryDelay ?? 2000));
            continue;
          }
          throw new ServerSleepingError();
        }

        const isSessionDead =
          (res.status === 404 && (
            text.includes("Session not found") ||
            text.includes("session not found") ||
            text.includes("Session expired") ||
            text.includes("session expired")
          )) ||
          res.status === 401;

        if (isSessionDead) {
          if (typeof window !== "undefined") {
            try {
              window.dispatchEvent(new CustomEvent("cinematch:session_expired"));
            } catch { /* ignore */ }
          }
          throw new SessionExpiredError(`API ${res.status}: ${text}`);
        }
        throw new Error(`API ${res.status}: ${text}`);
      }
      return res.json();
    } catch (err) {
      clearTimeout(timeoutId);

      if (attempt < maxRetries) {
        await new Promise((r) => setTimeout(r, options?.retryDelay ?? 2000));
        continue;
      }

      if (err instanceof ServerSleepingError || (err && typeof err === "object" && "isServerSleeping" in err)) {
        throw err;
      }
      if (isSessionExpiredError(err)) {
        throw err;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        throw new ServerSleepingError("Server response time exceeded timeout while waking from sleep mode.");
      }
      throw err;
    }
  }

  throw new ServerSleepingError();
}

/* ─── Types ─────────────────────────────────────────────────── */

export interface Movie {
  id: number;
  tmdb_id?: number;
  title: string;
  original_title?: string;
  year?: number;
  poster_path?: string;
  backdrop_path?: string;
  overview?: string;
  original_language?: string;
  genres?: string[];
  primary_genre?: string;
  vote_average?: number;
  vote_count?: number;
  director?: string;
  imdb_rating?: number;
  imdb_id?: string;
  runtime?: number;
  release_date?: string | null;
  status?: string | null;
  certification?: string | null;
}

export interface UserProfile {
  preferred_languages?: string[];
  preferred_genres?: string[];
  genre_picks?: string[];
  include_classics?: boolean;
  age_group?: string;
  region?: string;
  name?: string;
}

export interface UserSession {
  session_id: string;
  user_id: string;
  identifier: string;
  name?: string;
  picture?: string;
  is_returning: boolean;
  profile: UserProfile;
  onboarding_complete: boolean;
  onboarding_index: number;
  onboarding_total: number;
  onboarding_likes: number;
  min_likes_needed: number;
  has_recommendations: boolean;
  auth_token?: string;
}

export interface OnboardingState {
  session: UserSession;
  movie: Movie | null;
  feedback_counts: Record<string, number>;
  is_complete: boolean;
  is_ready: boolean;
  /** The slate from the current position on (the whole grid in grid mode). */
  slate?: Movie[];
  /** /api/onboarding/more only: how many titles were appended. */
  added?: number;
}

/** "swipe": the 24-card rating deck. "grid": pick favourites from a poster grid. */
export type OnboardingMode = "swipe" | "grid";

/** Fewest grid picks that finish onboarding (mirrors ONBOARDING_GRID_MIN_PICKS). */
export const ONBOARDING_GRID_MIN_PICKS = 3;

export interface Recommendation {
  id: number;
  tmdb_id?: number;
  title: string;
  year?: number;
  /** Interaction-acceleration score (7d vs 30d velocity), normalised 0–1. */
  trend_score?: number;
  /** TMDB popularity — audience-footprint signal for quality heuristics. */
  popularity?: number;
  poster_path?: string;
  backdrop_path?: string;
  overview?: string;
  genres?: string[];
  vote_average?: number;
  /** Fused model score, min-max normalised within its bucket. Rank-only:
   *  never a probability, never comparable across buckets. */
  score?: number;
  /** Semantic (BGE-M3 vs. liked titles) and collaborative (XSimGCL) signals, [0,1] per bucket. */
  semantic_score?: number | null;
  cf_score?: number | null;
  reason?: string;
  /** Client-only billboard label ("Top pick for you", "Trending now"). */
  kicker?: string;
  /** Client-only one-line reason under a rail poster ("Like Drishyam"). */
  cardReason?: string;
  /** The rated (liked/loved) title closest to this pick in BGE-M3 space, and
   *  that cosine. /multi only; absent from older backends and caches. */
  because_id?: number;
  because_title?: string;
  because_sim?: number;
  original_language?: string;
  director?: string;
  imdb_rating?: number;
  imdb_votes?: number;
  vote_count?: number;
  runtime?: number;
  primary_genre?: string;
  release_date?: string | null;
  status?: string | null;
  certification?: string | null;
}

export interface RecommendationPage {
  session: UserSession;
  movies: Recommendation[];
  status: string;
  total_pool_size: number;
}

/** Response shape for /api/recommendations/multi */
export interface MultiBucketResponse {
  session: UserSession;
  buckets: {
    english: Recommendation[];
    /** lang code → movies (e.g. { te: [...], hi: [...] }) */
    regional: Record<string, Recommendation[]>;
    global: Recommendation[];
  };
  total_pool_size: number;
  status: string;
  errors?: Record<string, string> | null;
  from_durable_cache?: boolean;
  needs_revalidation?: boolean;
}



export interface RecommendationPreferences {
  languages: string[];
  genres: string[];
  semantic_index: string;
  include_classics: boolean;
  age_group: string;
  region: string;
}

export interface HistoryItem {
  tmdb_id: number;
  title: string;
  poster_path?: string;
  rating: string;
  context: "onboarding" | "recommendation";
  year?: number;
  original_language?: string;
  primary_genre?: string;
  is_watchlist?: boolean;
}


export {
  REGION_OPTIONS,
  AGE_GROUP_OPTIONS,
  REGION_LANGUAGE_MAP,
  LANGUAGE_LABELS,
  languageLabel,
  regionLanguages,
} from "@/domain/config/appConfig";

export { recommendationId, preferencesFromProfile } from "@/domain/types/movie";

/* ─── Endpoints ─────────────────────────────────────────────── */

/** Exchange a Google Identity Services ID token for a CineMatch session. The
 *  returned session carries an `auth_token` used to silently re-establish the
 *  session on later visits (see apiAuthRefresh). */
export async function apiGoogleLogin(credential: string, ageConfirmed = false): Promise<UserSession> {
  return request<UserSession>("/api/auth/google", {
    method: "POST",
    body: JSON.stringify({ credential, age_confirmed: ageConfirmed }),
  });
}

/** Everything stored about the signed-in person, as a JSON download. */
export async function apiExportAccount(): Promise<Blob> {
  const res = await fetch(`${API_BASE}/api/account/export`, { credentials: "same-origin", cache: "no-store" });
  if (!res.ok) throw new Error(`API ${res.status}`);
  return res.blob();
}

/** Permanently erase the signed-in account and all data keyed to it. */
export async function apiDeleteAccount(): Promise<{ status: string }> {
  return request<{ status: string }>("/api/account", { method: "DELETE", retries: 0, timeout: 30000 });
}

/** Re-establish a session from a previously issued signed auth token. Throws on
 *  401 (expired/invalid) — callers should treat that as "must sign in again". */
export async function apiAuthRefresh(authToken: string): Promise<UserSession> {
  return request<UserSession>("/api/auth/refresh", {
    method: "POST",
    body: JSON.stringify({ auth_token: authToken }),
  });
}

/** P0: cookie-based refresh — relies on the httpOnly `auth_token` cookie set
 *  by the proxy (forwarded server-side as `x-auth-token`). No secret touches
 *  JS/localStorage. Same-origin fetch sends cookies automatically. */
export async function apiAuthRefreshFromCookie(): Promise<UserSession> {
  return request<UserSession>("/api/auth/refresh", {
    method: "POST",
    body: JSON.stringify({}),
  });
}

/** Best-effort server-side session invalidation on explicit logout. Failures are
 *  non-fatal — the client clears its local session regardless. */
export async function apiLogout(sessionId: string): Promise<void> {
  await request<{ status: string }>("/api/logout", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId }),
  });
}

/* ─── IMDB enrichment (detail modal only) ─────────────────────────────────────
 * Live IMDB rating for the detail modal. Best-effort and non-blocking: a null
 * result just means the modal keeps its instant CSV/TMDB rating. Small in-memory
 * LRU cache (mirroring similarCache/creditsCache) avoids refetching within a session. */

export interface ImdbTitle {
  imdb_id?: string;
  title?: string;
  year?: number;
  image?: string;
  plot?: string;
  runtime?: string;
  rating?: number; // upstream rating.star
  votes?: number;  // upstream rating.count
  genre?: string[];
}

const imdbTitleCache = new Map<string, ImdbTitle | null>();
const IMDB_TITLE_CACHE_MAX = 300;

/** Live IMDB info for a movie. Pass a tmdb_id (backend maps it to an imdb_id via
 *  the catalog) and/or an imdb_id directly. Returns null when nothing is found. */
export async function apiImdbTitle(opts: { tmdbId?: number; imdbId?: string }): Promise<ImdbTitle | null> {
  const key = opts.imdbId ? `i:${opts.imdbId}` : `t:${opts.tmdbId ?? ""}`;
  if (key === "t:") return null;
  if (imdbTitleCache.has(key)) {
    const hit = imdbTitleCache.get(key)!;
    imdbTitleCache.delete(key);
    imdbTitleCache.set(key, hit); // LRU touch
    return hit;
  }
  const params = new URLSearchParams();
  if (opts.imdbId) params.set("imdb_id", opts.imdbId);
  if (opts.tmdbId != null) params.set("tmdb_id", String(opts.tmdbId));
  let data: ImdbTitle | null = null;
  try {
    const res = await fetchSameOrigin(`/api/imdb/title?${params.toString()}`);
    if (res.ok) {
      const json = await res.json();
      data = json && json.imdb_id ? (json as ImdbTitle) : null;
    }
  } catch {
    data = null;
  }
  imdbTitleCache.set(key, data);
  if (imdbTitleCache.size > IMDB_TITLE_CACHE_MAX) {
    const oldest = imdbTitleCache.keys().next().value;
    if (oldest !== undefined) imdbTitleCache.delete(oldest);
  }
  return data;
}

export async function apiBuildSlate(
  sessionId: string,
  preferences: {
    age_group?: string;
    region?: string;
    languages?: string[];
    genres?: string[];
    include_classics?: boolean;
    semantic_index?: string;
    mode?: OnboardingMode;
  }
): Promise<OnboardingState> {
  return request<OnboardingState>("/api/onboarding/slate", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, ...preferences }),
    retries: 2,
    // must exceed proxy 30s timeout so slow cold-starts surface as a
    // structured SERVER_SLEEPING 500 (with inline retry) instead of a client
    // AbortError that previously hard-navigated to /500.
    timeout: 30000,
  });
}

export async function apiRateOnboarding(
  sessionId: string,
  tmdbId: number,
  rating: string,
  dwellMs: number = 0
): Promise<OnboardingState> {
  return request<OnboardingState>("/api/onboarding/rate", {
    method: "POST",
    body: JSON.stringify({
      session_id: sessionId,
      tmdb_id: tmdbId,
      rating,
      dwell_ms: dwellMs,
    }),
  });
}

/** Poster grid: finish onboarding with the picked titles (stored as loves). */
export async function apiOnboardingPicks(sessionId: string, picks: number[]): Promise<OnboardingState> {
  return request<OnboardingState>("/api/onboarding/picks", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, picks }),
  });
}

/** Poster grid "Show more": append more titles for the same profile. */
export async function apiOnboardingMore(sessionId: string): Promise<OnboardingState> {
  return request<OnboardingState>("/api/onboarding/more", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId }),
    timeout: 30000,
  });
}

export async function apiOnboardingNav(
  sessionId: string,
  direction: "prev" | "next"
): Promise<OnboardingState> {
  return request<OnboardingState>("/api/onboarding/nav", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, direction }),
  });
}

export async function apiUndoOnboarding(
  sessionId: string
): Promise<OnboardingState> {
  return request<OnboardingState>("/api/onboarding/undo", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export async function apiResetSession(
  sessionId: string
): Promise<{ status: string; session_id: string }> {
  return request<{ status: string; session_id: string }>("/api/onboarding/reset", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export async function apiEscapeObscure(
  sessionId: string
): Promise<OnboardingState> {
  return request<OnboardingState>("/api/onboarding/escape_obscure", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export async function apiGenerateRecommendations(
  sessionId: string,
  preferences?: {
    age_group?: string;
    region?: string;
    languages?: string[];
    genres?: string[];
    include_classics?: boolean;
    semantic_index?: string;
    update_profile?: boolean;
  }
): Promise<RecommendationPage> {
  return request<RecommendationPage>("/api/recommendations", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, ...preferences }),
    retries: 2,
    // see apiBuildSlate — must outlive the proxy timeout.
    timeout: 30000,
  });
}

// ── Multi-recommendations SWR cache (sessionStorage) ─────────────────────────────
// On revisit within MULTI_RECS_SWR_TTL_MS the dashboard paints instantly from
// the cached response; a background revalidation runs regardless so the next
// paint gets fresh personalised data.
const MULTI_RECS_SWR_TTL_MS = 5 * 60 * 1000; // 5 minutes

function _multiRecsKey(
  sessionId: string,
  prefs: Parameters<typeof apiMultiRecommendations>[1]
): string {
  // Derive a short deterministic key from preferences so different pref
  // combinations get separate cache slots.
  const sig = [
    prefs.languages.slice().sort().join(","),
    prefs.genres.slice().sort().join(","),
    prefs.age_group,
    prefs.region,
    prefs.include_classics ? "1" : "0",
    prefs.semantic_index,
    String(prefs.per_bucket_k ?? 50),
  ].join("|");
  return `multi_recs:${sessionId}:${sig}`;
}

function _multiRecsCacheRead(key: string): MultiBucketResponse | null {
  try {
    const raw = sessionStorage.getItem(key);
    if (!raw) return null;
    const { ts, data } = JSON.parse(raw) as { ts: number; data: MultiBucketResponse };
    if (Date.now() - ts > MULTI_RECS_SWR_TTL_MS) return null;
    return data;
  } catch {
    return null;
  }
}

function _multiRecsCacheWrite(key: string, data: MultiBucketResponse): void {
  try {
    sessionStorage.setItem(key, JSON.stringify({ ts: Date.now(), data }));
  } catch {
    // sessionStorage quota exceeded or unavailable — ignore gracefully.
  }
}

export async function apiMultiRecommendations(
  sessionId: string,
  preferences: {
    languages: string[];
    genres: string[];
    age_group: string;
    region: string;
    include_classics: boolean;
    semantic_index: string;
    per_bucket_k?: number;
    exclude_ids?: number[];
  },
  { revalidate = false, force = false }: { revalidate?: boolean; force?: boolean } = {}
): Promise<MultiBucketResponse> {
  const cacheKey = typeof sessionStorage !== "undefined"
    ? _multiRecsKey(sessionId, preferences)
    : "";

  // ── Stale-while-revalidate: return cached immediately if fresh enough ──
  if (!revalidate && !force && cacheKey) {
    const cached = _multiRecsCacheRead(cacheKey);
    if (cached) {
      // Kick off background revalidation without blocking the caller.
      void request<MultiBucketResponse>("/api/recommendations/multi", {
        method: "POST",
        body: JSON.stringify({ session_id: sessionId ?? "", ...preferences, force_refresh: false }),
        retries: 2,
        // see apiBuildSlate — must outlive the proxy timeout.
        timeout: 30000,
      }).then((fresh) => {
        if (cacheKey) _multiRecsCacheWrite(cacheKey, fresh);
      }).catch(() => { /* background refresh failure is silent */ });
      return cached;
    }
  }

  const result = await request<MultiBucketResponse>("/api/recommendations/multi", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId ?? "", ...preferences, force_refresh: force }),
    retries: 2,
    // see apiBuildSlate — must outlive the proxy timeout.
    timeout: 30000,
  });
  if (cacheKey) _multiRecsCacheWrite(cacheKey, result);
  return result;
}



export async function apiAnalyticsSwipe(
  sessionId: string,
  tmdbId: number,
  action: string,
  dwellMs: number = 0
): Promise<{ status: string; should_rerun: boolean }> {
  return request<{ status: string; should_rerun: boolean }>("/api/analytics/swipe", {
    method: "POST",
    body: JSON.stringify({
      session_id: sessionId,
      tmdb_id: tmdbId,
      action,
      dwell_ms: dwellMs,
    }),
  });
}

export async function apiRecommendationAction(
  sessionId: string,
  tmdbId: number,
  action: string,
  dwellMs: number = 0
): Promise<RecommendationPage> {
  return request<RecommendationPage>("/api/recommendations/action", {
    method: "POST",
    body: JSON.stringify({
      session_id: sessionId,
      tmdb_id: tmdbId,
      action,
      dwell_ms: dwellMs,
    }),
    // This endpoint reruns the full recommendation pipeline server-side; the
    // 6s default timed out on every auto-rebuild. Same budget as /multi —
    // must outlive the proxy timeout.
    timeout: 30000,
  });
}

export async function apiGetHistory(
  sessionId: string
): Promise<HistoryItem[]> {
  return request<HistoryItem[]>(`/api/history`, {
    headers: { "X-Session-Id": sessionId }
  });
}

/* ─── History cache (localStorage mirror of /api/history) ───
 * Your Collection paints from this cache instantly, then reconciles with the
 * server. Every surface that mutates history (dashboard cards, detail modal,
 * search) must invalidate it after a successful action, otherwise a fresh
 * cache makes the page trust a snapshot that predates the new watchlist add. */

function historyCacheKey(sessionId: string): string {
  return `history_cache_${sessionId}`;
}

/** Read the cached history array for a session. Returns null on miss/corruption. */
export function readHistoryCache<T = HistoryItem>(sessionId: string): T[] | null {
  try {
    const raw = localStorage.getItem(historyCacheKey(sessionId));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { data?: unknown };
    return Array.isArray(parsed.data) ? (parsed.data as T[]) : null;
  } catch {
    return null;
  }
}

/** Persist a history snapshot with a fresh timestamp. */
export function writeHistoryCache(sessionId: string, data: unknown): void {
  try {
    localStorage.setItem(historyCacheKey(sessionId), JSON.stringify({ data, ts: Date.now() }));
  } catch { /* storage full */ }
}

/** Drop the cached history copy. Call right after any successful
 *  /api/recommendations/action so Your Collection refetches instead of
 *  showing a stale list that's missing the movie just rated/watchlisted. */
export function invalidateHistoryCache(sessionId: string): void {
  try {
    localStorage.removeItem(historyCacheKey(sessionId));
  } catch { /* ignore */ }
}

export interface SearchResult {
  tmdb_id: number;
  title: string;
  year?: number;
  original_language: string;
  poster_path?: string;
  backdrop_path?: string;
  imdb_rating?: number;
  imdb_votes?: number;
  genres: string[];
  overview?: string;
}

export interface SearchResponse {
  results: SearchResult[];
  total: number;
}

export interface MultiSearchMovie extends SearchResult {
  primary_genre?: string;
  vote_average?: number;
  source: "db" | "tmdb" | "imdb";
  imdb_url?: string;
}
export interface MultiSearchTv {
  tmdb_id: number;
  name: string;
  year?: number;
  original_language?: string;
  poster_path?: string;
  backdrop_path?: string;
  overview?: string;
  genres: string[];
  vote_average?: number;
}
export interface MultiSearchPerson {
  tmdb_id: number;
  name: string;
  profile_path?: string;
  known_for_department?: string;
  popularity?: number;
  known_for: Array<{ id: number; title: string; media_type?: string; poster_path?: string }>;
}
/** Mixed best-match row: movies, TV, and people ranked on one relevance scale. */
export type MultiSearchTopItem =
  | ({ media_type: "movie" } & MultiSearchMovie)
  | ({ media_type: "tv" } & MultiSearchTv)
  | ({ media_type: "person" } & MultiSearchPerson);

export interface MultiSearchResponse {
  movies: MultiSearchMovie[];
  tv: MultiSearchTv[];
  people: MultiSearchPerson[];
  top?: MultiSearchTopItem[];
}

// Tiny LRU keyed by query string. Multi-search is heavy (5 parallel TMDB calls
// per request); when the user types-deletes-types the same query we want an
// instant response. Cap is small because each entry can hold ~80 result objects.
const MULTI_SEARCH_CACHE_MAX = 30;
const multiSearchCache = new Map<string, MultiSearchResponse>();

/** Synchronous read of the multi-search cache. Returns null on miss.
 *  Used by the search page to render instantly when the user re-types a
 *  recent query — no async boundary, no flash of empty state. */
export function peekMultiSearchCache(query: string): MultiSearchResponse | null {
  const key = query.trim().toLowerCase();
  return multiSearchCache.get(key) ?? null;
}

export async function apiSearchMulti(query: string): Promise<MultiSearchResponse> {
  const key = query.trim().toLowerCase();
  const hit = multiSearchCache.get(key);
  if (hit) {
    // Refresh recency by re-inserting (Map preserves insertion order).
    multiSearchCache.delete(key);
    multiSearchCache.set(key, hit);
    return hit;
  }
  // P1: bounded timeout + catch — previously an abort/hang propagated uncaught
  // and a failure was indistinguishable from "no results".
  try {
    const res = await fetchSameOrigin(`/api/search/multi?q=${encodeURIComponent(query)}`);
    if (!res.ok) return { movies: [], tv: [], people: [] };
    const data: MultiSearchResponse = await res.json();
    multiSearchCache.set(key, data);
    if (multiSearchCache.size > MULTI_SEARCH_CACHE_MAX) {
      // Evict oldest entry.
      const oldest = multiSearchCache.keys().next().value;
      if (oldest !== undefined) multiSearchCache.delete(oldest);
    }
    return data;
  } catch {
    return { movies: [], tv: [], people: [] };
  }
}

export async function apiSearchMovies(
  query: string,
  limit: number = 20
): Promise<SearchResponse> {
  return request<SearchResponse>(
    `/api/search?q=${encodeURIComponent(query)}&limit=${limit}`
  );
}

export async function apiUpdatePreferences(
  sessionId: string,
  preferences: {
    languages?: string[];
    genres?: string[];
    semantic_index?: string;
    age_group?: string;
    region?: string;
    include_classics?: boolean;
  }
): Promise<UserSession> {
  return request<UserSession>("/api/preferences", {
    method: "PUT",
    body: JSON.stringify({ session_id: sessionId, ...preferences }),
    retries: 2,
    // see apiBuildSlate — must outlive the proxy timeout.
    timeout: 30000,
  });
}

// Similar-movies cache. Keyed by (tmdbId, sessionId or "anon", n) since results
// are personalized when a session is provided.
const SIMILAR_CACHE_MAX = 200;
const similarCache = new Map<string, Recommendation[]>();
const similarInflight = new Map<string, Promise<Recommendation[]>>();

/** Seed metadata for movies that may not exist in the backend catalog
 * (e.g. TMDB trending/upcoming titles on Explore). Lets /api/movies/similar
 * build a semantic seed without a server-side TMDB lookup. */
export interface SimilarSeedMeta {
  title?: string;
  overview?: string;
  genres?: string[];
  lang?: string;
  year?: number;
  preferredLanguages?: string[];
  selectedLanguagesOnly?: boolean;
}

export async function apiSimilarMovies(
  tmdbId: number,
  sessionId?: string | null,
  n = 10,
  meta?: SimilarSeedMeta
): Promise<Recommendation[]> {
  const prefLangsKey = meta?.preferredLanguages?.slice().sort().join(",") ?? "";
  const langOnlyKey = meta?.selectedLanguagesOnly ? "1" : "0";
  const key = `${tmdbId}:${sessionId ?? "anon"}:${n}:${prefLangsKey}:${langOnlyKey}`;
  const cached = similarCache.get(key);
  if (cached && cached.length > 0) return cached;
  const inflight = similarInflight.get(key);
  if (inflight) return inflight;
  const p = (async () => {
    try {
      const params = new URLSearchParams({ tmdb_id: String(tmdbId), n: String(n) });
      if (sessionId) params.set("session_id", sessionId);
      if (meta?.title) params.set("title", meta.title);
      if (meta?.overview) params.set("overview", meta.overview);
      if (meta?.genres?.length) params.set("genres", meta.genres.join(","));
      if (meta?.lang) params.set("lang", meta.lang);
      if (meta?.year) params.set("year", String(meta.year));
      if (meta?.preferredLanguages?.length) {
        params.set("preferred_languages", meta.preferredLanguages.join(","));
      }
      if (meta?.selectedLanguagesOnly) {
        params.set("selected_languages_only", "true");
      }

      let results: Recommendation[] = [];
      try {
        const data = await request<{ results: Recommendation[] }>(
          `/api/movies/similar?${params.toString()}`
        );
        results = data.results ?? [];
      } catch {
        /* Fall back to live TMDB recommendations below */
      }

      // If backend returned empty (e.g. newly announced 2026 title, uncataloged Explore movie, or timeout):
      if (results.length === 0 && tmdbId) {
        try {
          const tmdbRes = await fetchSameOrigin(`/api/tmdb/recommendations?id=${tmdbId}`);
          if (tmdbRes.ok) {
            const tmdbData = await tmdbRes.json();
            results = tmdbData.results ?? [];
            if (results.length > 0 && meta?.selectedLanguagesOnly && meta?.preferredLanguages?.length) {
              const allowed = new Set(meta.preferredLanguages.map((l) => l.toLowerCase()));
              results = results.filter((m) => !m.original_language || allowed.has(m.original_language.toLowerCase()));
            }
          }
        } catch {
          /* ignore */
        }
      }

      if (results.length > 0) {
        similarCache.set(key, results);
        if (similarCache.size > SIMILAR_CACHE_MAX) {
          const oldest = similarCache.keys().next().value;
          if (oldest !== undefined) similarCache.delete(oldest);
        }
      }
      return results;
    } finally {
      similarInflight.delete(key);
    }
  })();
  similarInflight.set(key, p);
  return p;
}

export type ExploreCategory =
  | "trending_day"
  | "trending_week"
  | "popular"
  | "top_rated"
  | "now_playing"
  | "upcoming";

export interface ExploreMovie {
  id: number;
  tmdb_id: number;
  title: string;
  original_title?: string;
  year?: number;
  release_date?: string | null;
  status?: string | null;
  runtime?: number | null;
  certification?: string | null;
  poster_path?: string;
  backdrop_path?: string;
  overview?: string;
  original_language?: string;
  vote_average?: number;
  vote_count?: number;
  genres?: string[];
  primary_genre?: string;
}

export interface ExploreResponse {
  results: ExploreMovie[];
  page: number;
  total_pages: number;
}

export type DiscoverSort =
  | "popularity.desc"
  | "popularity.asc"
  | "vote_average.desc"
  | "vote_average.asc"
  | "primary_release_date.desc"
  | "primary_release_date.asc"
  | "revenue.desc"
  | "title.asc";

export interface DiscoverFilters {
  sort_by?: DiscoverSort;
  with_genres?: number[];
  year_from?: number;
  year_to?: number;
  with_original_language?: string;
  vote_average_gte?: number;
  vote_count_gte?: number;
  region?: string;
  page?: number;
  /** Titles per page: 20 (TMDB's own, default) or 40. */
  per_page?: 20 | 40;
}

export async function apiDiscover(filters: DiscoverFilters): Promise<ExploreResponse> {
  const params = new URLSearchParams();
  if (filters.sort_by) params.set("sort_by", filters.sort_by);
  if (filters.with_genres?.length) params.set("with_genres", filters.with_genres.join(","));
  if (filters.year_from) params.set("year_from", String(filters.year_from));
  if (filters.year_to) params.set("year_to", String(filters.year_to));
  if (filters.with_original_language) params.set("with_original_language", filters.with_original_language);
  if (filters.vote_average_gte != null) params.set("vote_average_gte", String(filters.vote_average_gte));
  if (filters.vote_count_gte != null) params.set("vote_count_gte", String(filters.vote_count_gte));
  if (filters.region) params.set("region", filters.region);
  params.set("page", String(filters.page ?? 1));
  if (filters.per_page) params.set("per_page", String(filters.per_page));
  const res = await fetchSameOrigin(`/api/tmdb/discover?${params.toString()}`);
  if (!res.ok) throw new Error(`Discover fetch failed: ${res.status}`);
  return res.json();
}

/** Response shape from /api/tmdb/hero — trending movies + rotation epoch. */
export interface TrendingHeroResponse {
  results: Recommendation[];
  epoch: number;
}

/** Fetch trending / recently released movies for the hero carousel, personalised
 *  by the user's preferred languages and region. Falls back to empty results on
 *  any failure — the hero will use personal recommendation picks instead. */
export async function apiTrendingHero(
  languages: string[],
  genres: string[],
  region: string
): Promise<TrendingHeroResponse> {
  try {
    const params = new URLSearchParams();
    if (languages.length > 0) params.set("languages", languages.join(","));
    if (region) params.set("region", region);
    // genres param reserved for future server-side filtering
    void genres;
    const res = await fetchSameOrigin(`/api/tmdb/hero?${params.toString()}`, undefined, 8_000);
    if (!res.ok) return { results: [], epoch: 0 };
    const data = await res.json();
    return {
      results: (data.results ?? []) as Recommendation[],
      epoch: heroEpochNow(),
    };
  } catch {
    return { results: [], epoch: heroEpochNow() };
  }
}

/** The hero's 12-hour rotation window, from this device's clock. The
 *  server's epoch rode along with a response the edge may cache (it could
 *  lag a whole window), so the trending slots changed late. */
function heroEpochNow(): number {
  return Math.floor(Date.now() / (12 * 3600 * 1000));
}

export interface CastMember {
  id: number;
  name: string;
  character?: string | null;
  profile_path?: string | null;
}
export interface CrewMember {
  id: number;
  name: string;
  job?: string;
  profile_path?: string | null;
}
export interface CreditsResponse {
  cast: CastMember[];
  directors: CrewMember[];
  writers: CrewMember[];
  logo_path?: string | null;
  logo_aspect_ratio?: number | null;
  /** English-preferred poster path (falls back to the default primary poster). */
  poster_path?: string | null;
  runtime?: number | null;
  certification?: string | null;
  status?: string | null;
  tagline?: string | null;
}

export interface PersonCredit {
  id: number;
  tmdb_id: number;
  title: string;
  year?: number;
  release_date?: string | null;
  poster_path?: string;
  media_type: "movie" | "tv";
  character?: string | null;
  job?: string | null;
  department?: string | null;
  vote_average?: number;
  popularity?: number;
  overview?: string;
}

export interface PersonDetail {
  id: number;
  name: string;
  biography: string;
  birthday: string | null;
  deathday: string | null;
  place_of_birth: string | null;
  gender: number;
  known_for_department: string | null;
  profile_path: string | null;
  also_known_as: string[];
  homepage: string | null;
  imdb_id: string | null;
  cast: PersonCredit[];
  crew: PersonCredit[];
  known_for: PersonCredit[];
}

export async function apiPerson(personId: number): Promise<PersonDetail | null> {
  // P1: previously an abort/hang threw uncaught from person pages.
  try {
    const res = await fetchSameOrigin(`/api/tmdb/person?id=${personId}`);
    if (!res.ok) return null;
    return res.json();
  } catch {
    return null;
  }
}

// Per-movie credits cache. Server already caches at the edge; this avoids
// re-parsing the JSON on repeat opens of the same movie modal.
const CREDITS_CACHE_MAX = 200;
const creditsCache = new Map<string, CreditsResponse>();
const creditsInflight = new Map<string, Promise<CreditsResponse>>();

export async function apiCredits(tmdbId: number, kind: "movie" | "tv" = "movie"): Promise<CreditsResponse> {
  const key = `${kind}:${tmdbId}`;
  const cached = creditsCache.get(key);
  if (cached) return cached;
  const inflight = creditsInflight.get(key);
  if (inflight) return inflight;
  const p = (async () => {
    try {
      const res = await fetchSameOrigin(`/api/tmdb/credits?id=${tmdbId}&kind=${kind}`);
      if (!res.ok) return { cast: [], directors: [], writers: [] };
      const data: CreditsResponse = await res.json();
      creditsCache.set(key, data);
      if (creditsCache.size > CREDITS_CACHE_MAX) {
        const oldest = creditsCache.keys().next().value;
        if (oldest !== undefined) creditsCache.delete(oldest);
      }
      return data;
    } finally {
      creditsInflight.delete(key);
    }
  })();
  creditsInflight.set(key, p);
  return p;
}

/**
 * Fire-and-forget warmer used on hover. Kicks off the credits + similar fetches
 * so the modal opens with data ready. Safe to call repeatedly — both targets
 * dedupe in-flight requests.
 */
export function prefetchMovieDetails(tmdbId: number, meta?: SimilarSeedMeta): void {
  if (!tmdbId) return;
  // No await: we just want the underlying cache to fill in the background.
  void apiCredits(tmdbId, "movie").catch(() => { });
  void apiSimilarMovies(tmdbId, null, 20, meta).catch(() => { });
}

const crossLangCache = new Map<string, Record<string, Recommendation[]>>();

/** The films closest to one title within each requested language
 *  (`/api/movies/crosslang`). Not personalised: callers drop rated titles. */
export async function apiCrossLanguage(
  tmdbId: number,
  languages: string[],
  perLang = 8,
  classics = false,
  includeOwn = false
): Promise<Record<string, Recommendation[]>> {
  const langs = [...new Set(languages.map((l) => l.toLowerCase()))].sort().slice(0, 4);
  if (!tmdbId || langs.length === 0) return {};
  const key = `${tmdbId}:${langs.join(",")}:${perLang}:${classics ? 1 : 0}:${includeOwn ? 1 : 0}`;
  const cached = crossLangCache.get(key);
  if (cached) return cached;
  const params = new URLSearchParams({
    tmdb_id: String(tmdbId),
    languages: langs.join(","),
    per_lang: String(perLang),
  });
  if (classics) params.set("classics", "true");
  if (includeOwn) params.set("include_own", "true");
  try {
    const data = await request<{ results?: Record<string, Recommendation[]> }>(`/api/movies/crosslang?${params.toString()}`);
    const results = data.results ?? {};
    if (Object.values(results).some((l) => l.length > 0)) crossLangCache.set(key, results);
    return results;
  } catch {
    // Older backend (404) or a sleeping Space: the rail just doesn't appear.
    return {};
  }
}

export interface TmdbGenre { id: number; name: string }
let genreCache: TmdbGenre[] | null = null;
export async function apiGenres(): Promise<TmdbGenre[]> {
  if (genreCache) return genreCache;
  // P1: previously an abort/hang threw uncaught from every surface using genres.
  try {
    const res = await fetchSameOrigin("/api/tmdb/genres");
    if (!res.ok) return [];
    const data = await res.json();
    genreCache = data.genres || [];
    return genreCache!;
  } catch {
    return [];
  }
}

export async function apiExplore(
  category: ExploreCategory,
  page: number = 1,
  region?: string,
  with_original_language?: string,
  with_genres?: string,
  sort_by?: string,
  /** Titles per page: 20 (TMDB's own) or 40. */
  perPage: 20 | 40 = 20,
  /** Release-year range (either side open). */
  years: { from?: number; to?: number } = {}
): Promise<ExploreResponse> {
  const params = new URLSearchParams({ category, page: String(page) });
  if (perPage !== 20) params.set("per_page", String(perPage));
  if (years.from) params.set("year_from", String(years.from));
  if (years.to) params.set("year_to", String(years.to));
  if (region) params.set("region", region);
  if (with_original_language) params.set("with_original_language", with_original_language);
  if (with_genres) params.set("with_genres", with_genres);
  if (sort_by) params.set("sort_by", sort_by);
  const res = await fetchSameOrigin(`/api/tmdb/explore?${params.toString()}`);
  if (!res.ok) throw new Error(`Explore fetch failed: ${res.status}`);
  return res.json();
}

/**
 * `srcset` for a TMDB image URL: the same artwork at other widths, so the
 * browser downloads and decodes only what the screen needs. A rail poster on
 * a 1x laptop screen takes w185 (~0.2 MB decoded) instead of w342 (~0.7 MB);
 * retina screens still get the sharp one. Non-TMDB URLs (placeholders) →
 * undefined, and the plain `src` is used.
 */
export function tmdbSrcSet(url: string | null | undefined, widths: number[]): string | undefined {
  if (!url) return undefined;
  const m = url.match(/^(https:\/\/image\.tmdb\.org\/t\/p\/)w\d+(\/.+)$/);
  if (!m) return undefined;
  return widths.map((w) => `${m[1]}w${w}${m[2]} ${w}w`).join(", ");
}

export function posterUrl(path: string | null | undefined, size = "w500"): string {
  if (!path) return "/poster_placeholder.svg";
  if (path.startsWith("http")) return path;
  return `https://image.tmdb.org/t/p/${size}${path}`;
}

/* ─── TMDB artwork metadata (poster / backdrop / logo) ─────────────────
 * One cache for every `/api/tmdb?id=` lookup. Posters, backdrops and hero
 * logos all come from the same response, but used to be fetched through
 * three independent caches — a non-English card with no backdrop fired two
 * identical requests, and the hero fired a third. A dashboard renders ~450
 * cards, so the duplication alone doubled edge-function invocations.
 *
 * Lookups also go through a small concurrency gate: firing hundreds of
 * requests at once saturates the browser's per-origin connection pool and
 * starves the requests the user is actually waiting on (the recommendations
 * call, the hero image).
 * ─────────────────────────────────────────────────────────────────────── */

export interface TmdbArtMeta {
  poster_path: string | null;
  backdrop_path: string | null;
  logo_path: string | null;
}

const EMPTY_ART: TmdbArtMeta = { poster_path: null, backdrop_path: null, logo_path: null };

// LRU-capped. A long browse session (Explore + Discover paging) can easily
// touch 500+ ids; Map insertion order doubles as recency.
const ART_CACHE_MAX = 800;
const artCache = new Map<number, TmdbArtMeta>();
const artInflight = new Map<number, Promise<TmdbArtMeta | null>>();

const ART_MAX_CONCURRENT = 6;
let artActive = 0;
const artQueue: Array<() => void> = [];

function runArtSlot<T>(task: () => Promise<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const start = () => {
      artActive++;
      task()
        .then(resolve, reject)
        .finally(() => {
          artActive--;
          artQueue.shift()?.();
        });
    };
    if (artActive < ART_MAX_CONCURRENT) start();
    else artQueue.push(start);
  });
}

function rememberArt(tmdbId: number, meta: TmdbArtMeta): void {
  artCache.delete(tmdbId);
  artCache.set(tmdbId, meta);
  if (artCache.size > ART_CACHE_MAX) {
    const oldest = artCache.keys().next().value;
    if (oldest !== undefined) artCache.delete(oldest);
  }
}

/** Synchronous cache peek — lets hooks render resolved art on first paint. */
export function peekTmdbArt(tmdbId: number): TmdbArtMeta | undefined {
  return artCache.get(tmdbId);
}

/** Resolves to null only on a transient failure (not cached, retried later). */
export function fetchTmdbArt(tmdbId: number): Promise<TmdbArtMeta | null> {
  const hit = artCache.get(tmdbId);
  if (hit) {
    rememberArt(tmdbId, hit); // touch for recency
    return Promise.resolve(hit);
  }
  const inflight = artInflight.get(tmdbId);
  if (inflight) return inflight;

  const promise = runArtSlot(async (): Promise<TmdbArtMeta | null> => {
    try {
      const res = await fetchSameOrigin(`/api/tmdb?id=${tmdbId}`);
      if (!res.ok) {
        // A definitive miss (4xx/5xx with a body) — cache it so a grid of
        // artless titles doesn't re-request on every remount.
        rememberArt(tmdbId, EMPTY_ART);
        return EMPTY_ART;
      }
      const data = await res.json();
      const meta: TmdbArtMeta = {
        poster_path: data?.poster_path || null,
        backdrop_path: data?.backdrop_path || null,
        logo_path: data?.logo_path || null,
      };
      rememberArt(tmdbId, meta);
      return meta;
    } catch {
      // Timeout / offline: don't poison the cache, let the next mount retry.
      return null;
    }
  }).finally(() => artInflight.delete(tmdbId));

  artInflight.set(tmdbId, promise);
  return promise;
}

/* ─── Trailer key (YouTube) for billboard previews ───────────────────── */
const trailerKeyCache = new Map<number, string | null>();
const trailerKeyInflight = new Map<number, Promise<string | null>>();

export function fetchTrailerKey(tmdbId: number): Promise<string | null> {
  if (trailerKeyCache.has(tmdbId)) return Promise.resolve(trailerKeyCache.get(tmdbId) ?? null);
  const inflight = trailerKeyInflight.get(tmdbId);
  if (inflight) return inflight;
  const p = fetchSameOrigin(`/api/tmdb-trailer?id=${tmdbId}`, undefined, 6_000)
    .then((res) => (res.ok ? res.json() : null))
    .then((data: { key?: string | null } | null) => {
      const key = data?.key ?? null;
      trailerKeyCache.set(tmdbId, key);
      return key;
    })
    .catch(() => null) // transient: not cached, a later hover retries
    .finally(() => trailerKeyInflight.delete(tmdbId));
  trailerKeyInflight.set(tmdbId, p);
  return p;
}

export async function fetchTmdbPoster(tmdbId: number): Promise<string | null> {
  return (await fetchTmdbArt(tmdbId))?.poster_path ?? null;
}

/* ─── Poster Prefetch ──────────────────────────── */

export async function prefetchPosters(
  movies: Array<{ poster_path?: string; id: number; tmdb_id?: number }>
): Promise<void> {
  const missing = movies.filter((m) => !m.poster_path);
  await Promise.allSettled(
    missing.map((m) => fetchTmdbPoster(m.tmdb_id ?? m.id))
  );
}

/**
 * Prefetch, but never make the caller wait longer than `budgetMs`. Used on
 * the first dashboard paint: most posters land inside the budget, and any
 * stragglers resolve in-place via usePoster instead of holding the whole
 * page on a skeleton (each lookup has a 10s timeout).
 */
export async function prefetchPostersWithin(
  movies: Array<{ poster_path?: string; id: number; tmdb_id?: number }>,
  budgetMs: number
): Promise<void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  await Promise.race([
    prefetchPosters(movies),
    new Promise<void>((resolve) => { timer = setTimeout(resolve, budgetMs); }),
  ]);
  if (timer) clearTimeout(timer);
}
