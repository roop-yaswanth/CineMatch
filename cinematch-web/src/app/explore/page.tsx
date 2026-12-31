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
  apiExplore,
  apiGenres,
  apiGetHistory,
  apiRecommendationAction,
  invalidateHistoryCache,
  readHistoryCache,
  writeHistoryCache,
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

/** Titles per load: the first page and each "Load More" (two TMDB pages). */
const EXPLORE_PAGE_SIZE = 40;

type MovieLike = Movie | Recommendation | ExploreMovie;

// ── Filter State (useReducer: 3 related booleans → 1 reducer for clarity) ──
interface FilterState {
  language: string;
  genre: string;
  sortBy: DiscoverSort;
  /** A YEAR_OPTIONS value ("" = any year). */
  years: string;
}
type FilterAction =
  | { type: "SET_LANGUAGE"; payload: string }
  | { type: "SET_GENRE"; payload: string }
  | { type: "SET_SORT"; payload: DiscoverSort }
  | { type: "SET_YEARS"; payload: string }
  | { type: "RESET" };

const DEFAULT_FILTERS: FilterState = { language: "", genre: "", sortBy: "popularity.desc", years: "" };

function filterReducer(state: FilterState, action: FilterAction): FilterState {
  switch (action.type) {
    case "SET_LANGUAGE": return { ...state, language: action.payload };
    case "SET_GENRE":    return { ...state, genre: action.payload };
    case "SET_SORT":     return { ...state, sortBy: action.payload };
    case "SET_YEARS":    return { ...state, years: action.payload };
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
  { id: "popular", label: "Popular", subtitle: "Audience favorites. Sort by Highest Rated for the all-time best." },
  { id: "now_playing", label: "Now Playing", subtitle: "In theatres now." },
  { id: "upcoming", label: "Upcoming", subtitle: "Coming soon." },
];

/**
 * Four views. "Top Rated" is Popular sorted by Highest Rated, and what
 * Discover added (years) is a filter on every view, so neither needs a tab.
 */
type TabId = Extract<ExploreCategory, "trending_day" | "popular" | "now_playing" | "upcoming">;

const TAB_OPTIONS: Array<{ id: TabId; label: string }> = [
  { id: "trending_day", label: "Trending" },
  { id: "popular", label: "Popular" },
  { id: "now_playing", label: "Now Playing" },
  { id: "upcoming", label: "Upcoming" },
];

// Mobile title menu: each view with its one-line description.
const VIEW_MENU_OPTIONS: Array<{ id: TabId; label: string; description: string }> = CATEGORIES.map((c) => ({
  id: c.id as TabId,
  label: c.id === "trending_day" ? "Trending" : c.label,
  description: c.subtitle,
}));

/** Release-year ranges (value = "from-to"; empty side = open). */
const YEAR_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "", label: "Any Year" },
  { value: "2020-", label: "2020s" },
  { value: "2010-2019", label: "2010s" },
  { value: "2000-2009", label: "2000s" },
  { value: "1990-1999", label: "1990s" },
  { value: "1980-1989", label: "1980s" },
  { value: "-1979", label: "Classics" },
];

function yearRange(v: string): { from?: number; to?: number } {
  const [from, to] = v.split("-");
  return { from: from ? Number(from) : undefined, to: to ? Number(to) : undefined };
}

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

  // Old links: ?tab=top_rated is Popular sorted by rating, ?tab=discover is Popular.
  const tabParam = searchParams?.get("tab") || "";
  const initialTab: TabId = (() => {
    if (tabParam === "top_rated" || tabParam === "discover") return "popular";
    const known: TabId[] = ["trending_day", "popular", "now_playing", "upcoming"];
    return (known as string[]).includes(tabParam) ? (tabParam as TabId) : "trending_day";
  })();
  const [tab, setTabState] = useState<TabId>(initialTab);

  const setTab = (next: TabId) => {
    setTabState(next);
    const url = next === "trending_day" ? "/explore" : `/explore?tab=${encodeURIComponent(next)}`;
    window.history.replaceState(null, "", url);
  };

  // Horizontal rows on phones: fade whichever edge has more to scroll.
  const segScrollRef = useEdgeFade();
  const filterScrollRef = useEdgeFade();

  // Filter state consolidated into one reducer (SRP: one state unit, one reducer to change)
  const [filters, dispatchFilter] = useReducer(
    filterReducer,
    (() => {
      // ?genre=<TMDB genre id> opens Explore already filtered (Search's
      // "Browse by genre" chips). Digits only: it goes into a query string.
      const genreParam = searchParams?.get("genre") || "";
      const base = /^\d{1,6}$/.test(genreParam) ? { ...DEFAULT_FILTERS, genre: genreParam } : DEFAULT_FILTERS;
      return tabParam === "top_rated" ? { ...base, sortBy: "vote_average.desc" as DiscoverSort } : base;
    })()
  );
  const { language: selectedLanguage, genre: selectedGenre, sortBy: sortByFilter, years: selectedYears } = filters;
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

    apiExplore(tab, 1, region, lang, genre, sort, EXPLORE_PAGE_SIZE, yearRange(selectedYears))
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
  }, [tab, region, selectedLanguage, selectedGenre, sortByFilter, selectedYears]);

  const loadMore = useCallback(async () => {
    if (gridLoading || gridPage >= gridTotalPages) return;
    setGridLoading(true);
    const lang = selectedLanguage || undefined;
    const genre = selectedGenre || undefined;
    const sort = sortByFilter !== "popularity.desc" ? sortByFilter : undefined;

    try {
      const next = await apiExplore(tab, gridPage + 1, region, lang, genre, sort, EXPLORE_PAGE_SIZE, yearRange(selectedYears));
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
  }, [tab, gridPage, gridTotalPages, gridLoading, region, selectedLanguage, selectedGenre, sortByFilter, selectedYears]);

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

        {/* Filters: the same row on every view */}
        {(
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

            {/* Release years (what the old Discover tab added) */}
            <FilterPill
              value={selectedYears}
              onChange={(v) => dispatchFilter({ type: "SET_YEARS", payload: v })}
              options={YEAR_OPTIONS}
              ariaLabel="Release years"
            />

          </div>
        )}
      </div>

      {/* Content */}
      <div className="app-container explore-content-container" style={{ flex: 1, width: "100%", padding: "32px 24px var(--s-bottom-clearance)" }}>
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
