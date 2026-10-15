"use client";

import { Suspense, useCallback, useEffect, useReducer, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import dynamic from "next/dynamic";
import MovieCard from "@/components/MovieCard";
import type { DetailMovie } from "@/components/modals/MovieDetailModal";
import MobileMenu from "@/components/MobileMenu";
import PageHeader from "@/components/ui/PageHeader";
import SegmentedControl from "@/components/ui/SegmentedControl";
import TitleMenu from "@/components/ui/TitleMenu";
import FilterPill from "@/components/ui/FilterPill";
import { useEdgeFade } from "@/lib/useEdgeFade";
import EmptyState from "@/components/ui/EmptyState";
import { SkeletonGrid } from "@/components/ui/Skeleton";

const MovieDetailModal = dynamic(() => import("@/components/modals/MovieDetailModal"), { ssr: false });
import { useSession } from "@/context/SessionContext";
import { useAuthGuard } from "@/hooks/useAuthGuard";
import { buildReactionsMap, type UserReactionEntry } from "@/hooks/useMovieActions";
import {
  apiDiscover,
  apiExplore,
  apiGenres,
  apiGetHistory,
  apiRecommendationAction,
  invalidateHistoryCache,
  readHistoryCache,
  writeHistoryCache,
  type DiscoverFilters,
  type DiscoverSort,
  type ExploreCategory,
  type ExploreMovie,
  type HistoryItem,
  type Movie,
  type Recommendation,
  type TmdbGenre,
} from "@/lib/api";
// Domain SSOT imports — SRP: definitions live in domain, pages import them.
import { LANGUAGE_OPTIONS } from "@/domain/config/appConfig";
import { AWARD_SHELVES, isAwardShelfId, type AwardShelfId } from "@/lib/film-extras-core";
import { fetchAwardShelf, type AwardShelfMovie } from "@/lib/filmExtras";

/** Titles per load: the first page and each "Load More" (two TMDB pages). */
const EXPLORE_PAGE_SIZE = 40;

type MovieLike = Movie | Recommendation | ExploreMovie;

// ── Filter State (useReducer: 3 related booleans → 1 reducer for clarity) ──
interface FilterState {
  language: string;
  genre: string;
  sortBy: DiscoverSort;
}
type FilterAction =
  | { type: "SET_LANGUAGE"; payload: string }
  | { type: "SET_GENRE"; payload: string }
  | { type: "SET_SORT"; payload: DiscoverSort }
  | { type: "RESET" };

const DEFAULT_FILTERS: FilterState = { language: "", genre: "", sortBy: "popularity.desc" };

function filterReducer(state: FilterState, action: FilterAction): FilterState {
  switch (action.type) {
    case "SET_LANGUAGE": return { ...state, language: action.payload };
    case "SET_GENRE":    return { ...state, genre: action.payload };
    case "SET_SORT":     return { ...state, sortBy: action.payload };
    case "RESET":        return DEFAULT_FILTERS;
    default:             return state;
  }
}

// ── Page constants ─────────────────────────────────────────────────────────

interface CategoryDef {
  id: ExploreCategory;
  label: string;
  subtitle: string;
}

const CATEGORIES: CategoryDef[] = [
  { id: "trending_day", label: "Trending Today", subtitle: "What everyone's watching right now." },
  { id: "popular", label: "Popular", subtitle: "Audience favorites this week." },
  { id: "top_rated", label: "Top Rated", subtitle: "All-time highest rated on TMDB." },
  { id: "now_playing", label: "Now Playing", subtitle: "In theatres now." },
  { id: "upcoming", label: "Upcoming", subtitle: "Coming soon." },
];

type TabId = ExploreCategory | "discover" | "awards";

const TAB_OPTIONS: Array<{ id: TabId; label: string }> = [
  { id: "trending_day", label: "Trending" },
  { id: "popular", label: "Popular" },
  { id: "top_rated", label: "Top Rated" },
  { id: "now_playing", label: "Now Playing" },
  { id: "upcoming", label: "Upcoming" },
  { id: "awards", label: "Awards" },
  { id: "discover", label: "Discover" },
];

// Mobile title menu: each view with its one-line description.
const VIEW_MENU_OPTIONS: Array<{ id: TabId; label: string; description: string }> = [
  ...CATEGORIES.map((c) => ({ id: c.id as TabId, label: c.id === "trending_day" ? "Trending" : c.label, description: c.subtitle })),
  { id: "awards", label: "Awards", description: "Oscar, Cannes, Venice and National Film Award winners." },
  { id: "discover", label: "Discover", description: "Filter the whole catalog by year, genre and more." },
];

const AWARD_OPTIONS = (Object.keys(AWARD_SHELVES) as AwardShelfId[]).map((id) => ({ value: id, label: AWARD_SHELVES[id].label }));

const SORT_OPTIONS: Array<{ value: DiscoverSort; label: string }> = [
  { value: "popularity.desc", label: "Most Popular" },
  { value: "vote_average.desc", label: "Highest Rated" },
  { value: "primary_release_date.desc", label: "Newest" },
  { value: "primary_release_date.asc", label: "Oldest" },
  { value: "revenue.desc", label: "Highest Revenue" },
  { value: "title.asc", label: "Title (A–Z)" },
];

/** toDetailMovie — maps ExploreMovie to the DetailMovie shape expected by MovieDetailModal. */
function toDetailMovie(m: ExploreMovie): DetailMovie {
  return { ...m, id: m.tmdb_id, runtime: m.runtime ?? undefined };
}

function ExploreSkeleton() {
  return (
    <div
      style={{
        minHeight: "100dvh",
        display: "flex",
        flexDirection: "column",
        background: "var(--color-bg)",
        fontFamily: "var(--font-sans)",
      }}
    >
      <header
        style={{
          position: "sticky",
          top: 0,
          zIndex: 40,
          height: "var(--s-header-h, 60px)",
          borderBottom: "1px solid var(--hairline)",
          background: "var(--color-bg)",
        }}
      />
      <div className="app-container" style={{ flex: 1, width: "100%", padding: "var(--s-5) var(--s-header-x) var(--s-bottom-clearance)" }}>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(var(--poster-w), 1fr))", gap: "20px 14px" }}>
          {Array.from({ length: 14 }).map((_, i) => (
            <div key={i} className="skeleton-shimmer skeleton-grain" style={{ aspectRatio: "2 / 3", borderRadius: "var(--radius-poster)" }} />
          ))}
        </div>
      </div>
    </div>
  );
}

export default function ExplorePage() {
  return (
    <Suspense fallback={<ExploreSkeleton />}>
      <ExplorePageInner />
    </Suspense>
  );
}

function ExplorePageInner() {
  const searchParams = useSearchParams();
  const { session, isLoading, logout } = useSession();
  useAuthGuard();

  const initialTab: TabId = (() => {
    const t = searchParams?.get("tab") || "";
    const known: TabId[] = ["trending_day", "popular", "top_rated", "now_playing", "upcoming", "awards", "discover"];
    return (known as string[]).includes(t) ? (t as TabId) : "trending_day";
  })();
  const [tab, setTabState] = useState<TabId>(initialTab);

  const [award, setAwardState] = useState<AwardShelfId>(() => {
    const a = searchParams?.get("award") ?? null;
    return isAwardShelfId(a) ? a : "best-picture";
  });

  const setTab = (next: TabId) => {
    setTabState(next);
    const url =
      next === "trending_day" ? "/explore"
        : next === "awards" ? `/explore?tab=awards&award=${award}`
          : `/explore?tab=${encodeURIComponent(next)}`;
    window.history.replaceState(null, "", url);
  };

  const setAward = (next: AwardShelfId) => {
    setAwardState(next);
    window.history.replaceState(null, "", `/explore?tab=awards&award=${next}`);
  };

  // Horizontal rows on phones: fade whichever edge has more to scroll.
  const segScrollRef = useEdgeFade();
  const filterScrollRef = useEdgeFade();

  // Filter state consolidated into one reducer (SRP: one state unit, one reducer to change)
  const [filters, dispatchFilter] = useReducer(filterReducer, DEFAULT_FILTERS);
  const { language: selectedLanguage, genre: selectedGenre, sortBy: sortByFilter } = filters;
  const [genresList, setGenresList] = useState<TmdbGenre[]>([]);

  useEffect(() => {
    apiGenres().then(setGenresList).catch(() => { });
  }, []);

  const [grid, setGrid] = useState<ExploreMovie[]>([]);
  const [gridPage, setGridPage] = useState(1);
  const [gridTotalPages, setGridTotalPages] = useState(1);
  const [gridLoading, setGridLoading] = useState(false);

  const [active, setActive] = useState<DetailMovie | null>(null);
  const seenIds = useRef<Set<number>>(new Set());

  const region = session?.profile?.region || undefined;

  // Load paginated grid for a specific category
  useEffect(() => {
    if (tab === "discover" || tab === "awards") return;
    let cancelled = false;
    /* eslint-disable react-hooks/set-state-in-effect */
    setGrid([]);
    setGridPage(1);
    setGridTotalPages(1);
    /* eslint-enable react-hooks/set-state-in-effect */
    seenIds.current = new Set();
    setGridLoading(true);

    const lang = selectedLanguage || undefined;
    const genre = selectedGenre || undefined;
    const sort = sortByFilter !== "popularity.desc" ? sortByFilter : undefined;

    apiExplore(tab, 1, region, lang, genre, sort, EXPLORE_PAGE_SIZE)
      .then((r) => {
        if (cancelled) return;
        const fresh = r.results.filter((m) => {
          if (seenIds.current.has(m.tmdb_id)) return false;
          seenIds.current.add(m.tmdb_id);
          return true;
        });
        setGrid(fresh);
        setGridPage(r.page);
        setGridTotalPages(r.total_pages);
      })
      .catch(() => { })
      .finally(() => { if (!cancelled) setGridLoading(false); });
    return () => { cancelled = true; };
  }, [tab, region, selectedLanguage, selectedGenre, sortByFilter]);

  const loadMore = useCallback(async () => {
    if (tab === "discover" || tab === "awards" || gridLoading || gridPage >= gridTotalPages) return;
    setGridLoading(true);
    const lang = selectedLanguage || undefined;
    const genre = selectedGenre || undefined;
    const sort = sortByFilter !== "popularity.desc" ? sortByFilter : undefined;

    try {
      const next = await apiExplore(tab, gridPage + 1, region, lang, genre, sort, EXPLORE_PAGE_SIZE);
      const fresh = next.results.filter((m) => {
        if (seenIds.current.has(m.tmdb_id)) return false;
        seenIds.current.add(m.tmdb_id);
        return true;
      });
      setGrid((prev) => [...prev, ...fresh]);
      setGridPage(next.page);
      setGridTotalPages(next.total_pages);
    } catch { /* ignore */ }
    finally { setGridLoading(false); }
  }, [tab, gridPage, gridTotalPages, gridLoading, region, selectedLanguage, selectedGenre, sortByFilter]);

  const [userReactions, setUserReactions] = useState<Record<number, UserReactionEntry>>(() => {
    if (!session?.session_id) return {};
    const cached = readHistoryCache<HistoryItem>(session.session_id);
    return cached ? buildReactionsMap(cached) : {};
  });

  useEffect(() => {
    if (!session?.session_id) return;
    let cancelled = false;
    apiGetHistory(session.session_id)
      .then((history) => {
        if (cancelled || !Array.isArray(history)) return;
        writeHistoryCache(session.session_id, history);
        setUserReactions((prev) => ({ ...buildReactionsMap(history), ...prev }));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [session?.session_id]);

  // Unified action handler (SRP: one handler, not two with duplicate logic)
  // handleQuickAction and handleAction were identical in behavior; merged here.
  const handleMovieAction = useCallback(
    async (m: MovieLike | DetailMovie, action: "love" | "like" | "dislike" | "watchlist" | "skip" | "remove" | "remove_rating" | "remove_watchlist") => {
      if (!session) return;
      const targetId = ("tmdb_id" in m && m.tmdb_id) ? m.tmdb_id : (m as { id: number }).id;
      if (action !== "skip") {
        setUserReactions((prev) => {
          const cur = prev[targetId] || {};
          if (action === "watchlist") return { ...prev, [targetId]: { ...cur, watchlist: true } };
          if (action === "remove_watchlist") return { ...prev, [targetId]: { ...cur, watchlist: false } };
          if (action === "remove_rating") return { ...prev, [targetId]: { ...cur, rating: undefined } };
          if (action === "remove") {
            const next = { ...prev };
            delete next[targetId];
            return next;
          }
          return { ...prev, [targetId]: { ...cur, rating: action } };
        });
      }
      try {
        await apiRecommendationAction(session.session_id, targetId, action);
        invalidateHistoryCache(session.session_id);
      } catch { /* ignore — optimistic update already applied */ }
    },
    [session]
  );

  // Narrow type wrappers for children that have tighter prop signatures
  const handleQuickAction = useCallback(
    (m: MovieLike, action: "love" | "like" | "dislike" | "watchlist") => void handleMovieAction(m, action),
    [handleMovieAction]
  );
  const handleAction = useCallback(
    (action: "love" | "like" | "dislike" | "watchlist" | "skip" | "remove" | "remove_rating" | "remove_watchlist") => active && void handleMovieAction(active, action),
    [handleMovieAction, active]
  );

  if (isLoading || !session) {
    return <div style={{ minHeight: "100dvh", background: "var(--color-bg)" }} />;
  }

  const isDiscover = tab === "discover";
  const isAwards = tab === "awards";

  return (
    <div style={{ minHeight: "100dvh", background: "var(--color-bg)", display: "flex", flexDirection: "column" }}>
      <PageHeader
        title={
          <TitleMenu
            eyebrow="Explore"
            options={VIEW_MENU_OPTIONS}
            value={tab}
            onChange={setTab}
          />
        }
        hideBackButton
        showNavTabs
        showSearchButton
        rightSlot={
          session ? (
            <MobileMenu onLogout={logout} />
          ) : null
        }
      />

      {/* Category Tabs & Filter Bar at top of page body */}
      {/* Desktop: one toolbar — category control on the left, filters in the
          right corner (wrapping below, still right-aligned, when narrow).
          Phones: the title menu switches views; only the filters remain. */}
      <div className="explore-toolbar" style={{ width: "100%", background: "var(--color-bg)", borderBottom: "1px solid rgba(255, 255, 255, 0.06)", paddingTop: "6px" }}>
        {/* Category views — one glass segmented control (exactly one is
            always selected). Desktop only. */}
        <div ref={segScrollRef} className="seg-scroller edge-fade explore-seg-row" style={{ padding: "0 var(--s-header-x) 10px" }}>
          <SegmentedControl
            options={TAB_OPTIONS}
            value={tab}
            onChange={setTab}
            ariaLabel="Explore categories"
          />
        </div>

        {/* Awards: which award's winners */}
        {isAwards && (
          <div className="explore-filter-row" style={{ display: "flex", alignItems: "center", gap: "8px", padding: "0 var(--s-header-x) 12px" }}>
            <FilterPill
              value={award}
              onChange={(v) => isAwardShelfId(v) && setAward(v)}
              options={AWARD_OPTIONS}
              active
              ariaLabel="Award"
            />
          </div>
        )}

        {/* Global Explore Filters — only shown for standard Category tabs */}
        {!isDiscover && !isAwards && (
          <div
            ref={filterScrollRef}
            className="explore-filter-row edge-fade"
            style={{
              display: "flex",
              alignItems: "center",
              gap: "8px",
              padding: "0 var(--s-header-x) 12px",
              overflowX: "auto",
              scrollbarWidth: "none",
            }}
          >
            {/* Language filter */}
            <FilterPill
              value={selectedLanguage}
              onChange={(v) => dispatchFilter({ type: "SET_LANGUAGE", payload: v })}
              options={LANGUAGE_OPTIONS}
              ariaLabel="Language"
            />

            {/* Genre filter */}
            <FilterPill
              value={selectedGenre}
              onChange={(v) => dispatchFilter({ type: "SET_GENRE", payload: v })}
              ariaLabel="Genre"
              options={[
                { value: "", label: "All Genres" },
                ...genresList.map((g) => ({ value: String(g.id), label: g.name })),
              ]}
            />

            {/* Sort by filter */}
            <FilterPill
              value={sortByFilter}
              onChange={(v) => dispatchFilter({ type: "SET_SORT", payload: v as DiscoverSort })}
              options={SORT_OPTIONS}
              active={sortByFilter !== "popularity.desc"}
              ariaLabel="Sort by"
            />

          </div>
        )}
      </div>

      {/* Content */}
      <div className="app-container explore-content-container" style={{ flex: 1, width: "100%", padding: "32px 24px var(--s-bottom-clearance)" }}>
        {isAwards ? (
          <Awards
            award={award}
            userReactions={userReactions}
            onSelect={(m) => setActive(toDetailMovie(m))}
            onQuickAction={handleQuickAction}
          />
        ) : isDiscover ? (
          <Discover
            region={region}
            userReactions={userReactions}
            onSelect={(m) => setActive(toDetailMovie(m))}
            onQuickAction={handleQuickAction}
          />
        ) : (
          <Grid
            movies={grid}
            loading={gridLoading}
            userReactions={userReactions}
            canLoadMore={gridPage < gridTotalPages}
            onLoadMore={loadMore}
            onSelect={(m) => setActive(toDetailMovie(m))}
            onQuickAction={handleQuickAction}
            categoryId={tab}
          />
        )}
      </div>

      <MovieDetailModal
        isOpen={!!active}
        onClose={() => setActive(null)}
        movie={active}
        onMovieSelect={(m) => setActive(m)}
        onAction={handleAction}
        sessionId={session?.session_id ?? null}
        userRegion={session?.profile?.region ?? null}
      />
    </div>
  );
}

/* ─── Grid View ─── */
function Grid({
  movies,
  loading,
  userReactions = {},
  canLoadMore,
  onLoadMore,
  onSelect,
  onQuickAction,
  categoryId,
}: {
  movies: ExploreMovie[];
  loading: boolean;
  userReactions?: Record<number, UserReactionEntry>;
  canLoadMore: boolean;
  onLoadMore: () => void;
  onSelect: (m: ExploreMovie) => void;
  onQuickAction?: (movie: MovieLike, action: "love" | "like" | "dislike" | "watchlist") => void;
  categoryId: ExploreCategory;
}) {
  const cat = CATEGORIES.find((c) => c.id === categoryId);

  return (
    <div>
      {/* Phones: the title menu already names the view, so this block is
          visually hidden there (kept for screen readers). */}
      <div className="explore-section-head" style={{ marginBottom: "24px" }}>
        <h2 className="h-section" style={{ fontSize: "20px", fontWeight: 700 }}>
          {cat?.label || "Explore"}
        </h2>
        {cat?.subtitle && (
          <p className="t-meta" style={{ margin: "4px 0 0" }}>
            {cat.subtitle}
          </p>
        )}
      </div>

      {movies.length === 0 && !loading ? (
        <EmptyState title="No movies found" description="Try clearing some filters or changing your selection." />
      ) : (
        <>
          <div className="explore-grid">
            {movies.map((m) => (
              <div key={m.tmdb_id} style={{ cursor: "pointer" }} onClick={() => onSelect(m)}>
                <MovieCard
                  movie={m}
                  userRating={userReactions[m.tmdb_id]?.rating}
                  isWatchlist={userReactions[m.tmdb_id]?.watchlist}
                  onQuickAction={onQuickAction}
                />
              </div>
            ))}
          </div>

          {loading && (
            <div style={{ marginTop: "20px" }}>
              <SkeletonGrid count={8} />
            </div>
          )}

          {canLoadMore && !loading && (
            <div style={{ textAlign: "center", marginTop: "32px" }}>
              <button
                onClick={onLoadMore}
                className="btn btn-secondary"
              >
                Load More
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}

/* ─── Awards ─── */
/**
 * Every winner of one award, newest first (Wikidata via /api/film/awards,
 * with TMDB artwork). Display only: the list is the award's, not ours, so
 * it is never re-ranked by any rating.
 */
function Awards({
  award,
  userReactions = {},
  onSelect,
  onQuickAction,
}: {
  award: AwardShelfId;
  userReactions?: Record<number, UserReactionEntry>;
  onSelect: (m: ExploreMovie) => void;
  onQuickAction?: (movie: MovieLike, action: "love" | "like" | "dislike" | "watchlist") => void;
}) {
  const [state, setState] = useState<{ award: AwardShelfId; movies: AwardShelfMovie[] | null; failed: boolean } | null>(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let cancelled = false;
    fetchAwardShelf(award)
      .then((movies) => { if (!cancelled) setState({ award, movies, failed: false }); })
      .catch(() => { if (!cancelled) setState({ award, movies: null, failed: true }); });
    return () => { cancelled = true; };
  }, [award, retry]);
  const current = state?.award === award ? state : null;
  const shelf = AWARD_SHELVES[award];

  return (
    <div>
      <div className="explore-section-head" style={{ marginBottom: "24px" }}>
        <h2 className="h-section" style={{ fontSize: "20px", fontWeight: 700 }}>{shelf.label}</h2>
        <p className="t-meta" style={{ margin: "4px 0 0" }}>
          {shelf.subtitle} Winner lists from Wikidata.
        </p>
      </div>
      {!current ? (
        <SkeletonGrid count={12} />
      ) : current.failed ? (
        <div style={{ textAlign: "center" }}>
          <EmptyState title="Couldn't load the winners" description="The awards list is busy right now." />
          <button className="btn btn-secondary" style={{ marginTop: "16px" }} onClick={() => { setState(null); setRetry((n) => n + 1); }}>
            Try again
          </button>
        </div>
      ) : (current.movies ?? []).length === 0 ? (
        <EmptyState title="No winners found" description="Try another award." />
      ) : (
        <div className="explore-grid">
          {(current.movies ?? []).map((m) => (
            <div key={m.tmdb_id} style={{ cursor: "pointer" }} onClick={() => onSelect(m)}>
              <MovieCard
                movie={m}
                userRating={userReactions[m.tmdb_id]?.rating}
                isWatchlist={userReactions[m.tmdb_id]?.watchlist}
                onQuickAction={onQuickAction}
              />
              {m.award_year && <div className="explore-award-year">Won {m.award_year}</div>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ─── Discover ─── */
const CURRENT_YEAR = new Date().getFullYear();

function Discover({
  region,
  userReactions = {},
  onSelect,
  onQuickAction,
}: {
  region?: string;
  userReactions?: Record<number, UserReactionEntry>;
  onSelect: (m: ExploreMovie) => void;
  onQuickAction?: (movie: MovieLike, action: "love" | "like" | "dislike" | "watchlist") => void;
}) {
  const [genres, setGenres] = useState<TmdbGenre[]>([]);
  const [filters, setFilters] = useState<DiscoverFilters>({
    sort_by: "popularity.desc",
    with_genres: [],
    region,
  });

  const [results, setResults] = useState<ExploreMovie[]>([]);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [loading, setLoading] = useState(false);
  const seen = useRef<Set<number>>(new Set());

  useEffect(() => {
    apiGenres().then(setGenres).catch(() => { });
  }, []);

  useEffect(() => {
    let cancelled = false;
    /* eslint-disable react-hooks/set-state-in-effect */
    setResults([]);
    setPage(1);
    setTotalPages(1);
    /* eslint-enable react-hooks/set-state-in-effect */
    seen.current = new Set();
    setLoading(true);
    apiDiscover({ ...filters, page: 1, per_page: EXPLORE_PAGE_SIZE })
      .then((r) => {
        if (cancelled) return;
        const fresh = r.results.filter((m) => {
          if (seen.current.has(m.tmdb_id)) return false;
          seen.current.add(m.tmdb_id);
          return true;
        });
        setResults(fresh);
        setPage(r.page);
        setTotalPages(r.total_pages);
      })
      .catch(() => { })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [filters]);

  const loadMore = useCallback(async () => {
    if (loading || page >= totalPages) return;
    setLoading(true);
    try {
      const next = await apiDiscover({ ...filters, page: page + 1, per_page: EXPLORE_PAGE_SIZE });
      const fresh = next.results.filter((m) => {
        if (seen.current.has(m.tmdb_id)) return false;
        seen.current.add(m.tmdb_id);
        return true;
      });
      setResults((p) => [...p, ...fresh]);
      setPage(next.page);
      setTotalPages(next.total_pages);
    } catch { /* ignore */ }
    finally { setLoading(false); }
  }, [filters, page, totalPages, loading]);

  const toggleGenre = (id: number) => {
    setFilters((f) => {
      const cur = f.with_genres || [];
      const next = cur.includes(id) ? cur.filter((g) => g !== id) : [...cur, id];
      return { ...f, with_genres: next };
    });
  };

  const reset = () => setFilters({ sort_by: "popularity.desc", with_genres: [], region });

  const hasFilters = Boolean(
    filters.with_original_language ||
    (filters.with_genres && filters.with_genres.length > 0) ||
    filters.sort_by !== "popularity.desc" ||
    filters.year_from ||
    filters.year_to
  );

  return (
    <div>
      {/* ── Discover Filter Panel ── */}
      <div
        className="glass-card"
        style={{
          padding: "20px",
          marginBottom: "24px",
        }}
      >
        {/* Top row: dropdowns */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(140px, 1fr))",
            gap: "12px",
            marginBottom: "16px",
          }}
        >
          <FilterField label="Sort by">
            <FilterPill
              value={filters.sort_by || "popularity.desc"}
              onChange={(v) => setFilters((f) => ({ ...f, sort_by: v as DiscoverSort }))}
              active={filters.sort_by !== "popularity.desc"}
              options={SORT_OPTIONS.map((o) => ({ value: o.value, label: o.label }))}
              ariaLabel="Sort by"
            />
          </FilterField>

          <FilterField label="Language">
            <FilterPill
              value={filters.with_original_language || ""}
              onChange={(v) => setFilters((f) => ({ ...f, with_original_language: v || undefined }))}
              ariaLabel="Language"
              options={[
                { value: "", label: "Any Language" },
                ...LANGUAGE_OPTIONS.filter((o) => o.value !== "all"),
              ]}
            />
          </FilterField>

          <FilterField label="Year from">
            <NumberInput
              value={filters.year_from}
              min={1900}
              max={CURRENT_YEAR + 5}
              placeholder="Any"
              onChange={(v) => setFilters((f) => ({ ...f, year_from: v }))}
            />
          </FilterField>

          <FilterField label="Year to">
            <NumberInput
              value={filters.year_to}
              min={1900}
              max={CURRENT_YEAR + 5}
              placeholder="Any"
              onChange={(v) => setFilters((f) => ({ ...f, year_to: v }))}
            />
          </FilterField>
        </div>

        {/* Genre chips */}
        <div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "8px" }}>
            <span className="h-eyebrow">
              Genres
            </span>
            {Boolean(filters.with_genres?.length) && (
              <span style={{ fontSize: "11px", color: "var(--color-accent-strong)", fontWeight: 500 }}>
                {filters.with_genres!.length} selected
              </span>
            )}
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
            {genres.map((g) => {
              const isActive = (filters.with_genres || []).includes(g.id);
              return (
                <button
                  key={g.id}
                  onClick={() => toggleGenre(g.id)}
                  style={{
                    padding: "6px 13px",
                    borderRadius: "var(--radius-pill)",
                    border: isActive
                      ? "1px solid rgba(255, 255, 255, 0.35)"
                      : "1px solid var(--hairline)",
                    background: isActive
                      ? "rgba(255, 255, 255, 0.16)"
                      : "var(--glass-chrome)",
                    color: isActive ? "#ffffff" : "var(--color-text-muted)",
                    fontSize: "12px",
                    fontWeight: isActive ? 600 : 500,
                    cursor: "pointer",
                    boxShadow: isActive ? "0 1px 0 0 rgba(255, 255, 255, 0.15) inset, 0 2px 8px rgba(0, 0, 0, 0.25)" : "none",
                    transition: "all var(--dur-base) var(--ease-out)",
                  }}
                >
                  {g.name}
                </button>
              );
            })}
          </div>
        </div>

        {/* Reset */}
        {hasFilters && (
          <div style={{ display: "flex", justifyContent: "flex-end", marginTop: "12px" }}>
            <button
              onClick={reset}
              style={{
                background: "rgba(var(--rgb-dislike), 0.10)",
                border: "1px solid rgba(var(--rgb-dislike), 0.28)",
                color: "var(--color-danger)",
                borderRadius: "20px",
                padding: "5px 14px",
                fontSize: "12px",
                fontWeight: 500,
                cursor: "pointer",
                transition: "all 0.15s ease",
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
              }}
            >
              <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
              </svg>
              Reset filters
            </button>
          </div>
        )}
      </div>

      {/* ── Results Grid ── */}
      {results.length === 0 && !loading ? (
        <EmptyState title="No matching movies" description="Try broadening your Discover filters." />
      ) : (
        <>
          <div className="explore-grid">
            {results.map((m) => (
              <div key={m.tmdb_id} style={{ cursor: "pointer" }} onClick={() => onSelect(m)}>
                <MovieCard
                  movie={m}
                  userRating={userReactions[m.tmdb_id]?.rating}
                  isWatchlist={userReactions[m.tmdb_id]?.watchlist}
                  onQuickAction={onQuickAction}
                />
              </div>
            ))}
          </div>

          {loading && (
            <div style={{ marginTop: "20px" }}>
              <SkeletonGrid count={8} />
            </div>
          )}

          {page < totalPages && !loading && (
            <div style={{ textAlign: "center", marginTop: "32px" }}>
              <button
                onClick={loadMore}
                className="btn btn-secondary"
              >
                Load More
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
}

/* ─── Shared sub-components ─── */

function FilterField({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "5px" }}>
      <label className="h-eyebrow">
        {label}
      </label>
      {children}
    </div>
  );
}

function NumberInput({
  value,
  min,
  max,
  placeholder,
  onChange,
}: {
  value?: number;
  min: number;
  max: number;
  placeholder: string;
  onChange: (v?: number) => void;
}) {
  return (
    <input
      type="number"
      min={min}
      max={max}
      value={value ?? ""}
      placeholder={placeholder}
      onChange={(e) => {
        const v = parseInt(e.target.value, 10);
        onChange(Number.isNaN(v) ? undefined : v);
      }}
      style={{
        appearance: "none",
        WebkitAppearance: "none",
        background: "var(--glass-chrome)",
        border: "1px solid var(--hairline)",
        borderRadius: "var(--radius-pill)",
        color: "var(--color-text-secondary)",
        padding: "7px 14px",
        fontSize: "16px",
        fontWeight: 500,
        outline: "none",
        width: "100%",
        boxSizing: "border-box",
        transition: "all var(--dur-base) var(--ease-out)",
      }}
    />
  );
}
