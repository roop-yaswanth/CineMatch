"use client";

import { useState, useEffect, useMemo } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { spring } from "@/lib/motion";
import { MovieCard } from "@/components/MovieCard";

import dynamic from "next/dynamic";
import {
  apiGetHistory,
  isSessionExpiredError,
  languageLabel,
  apiRecommendationAction,
  readHistoryCache,
  writeHistoryCache,
  type HistoryItem,
} from "@/lib/api";
import PageHeader from "@/components/ui/PageHeader";
import FilterPill from "@/components/ui/FilterPill";
import EmptyState from "@/components/ui/EmptyState";
import MobileMenu from "@/components/MobileMenu";
import { useSession } from "@/context/SessionContext";
import type { DetailMovie } from "@/components/modals/MovieDetailModal";
import { toDetailMovie } from "@/domain/types/movie";

const MovieDetailModal = dynamic(() => import("@/components/modals/MovieDetailModal"), { ssr: false });

interface Props {
  sessionId: string;
  onClose: () => void;
  initialFilter?: InteractionFilter;
}

type InteractionFilter = "all" | "love" | "like" | "dislike" | "not_watched" | "watchlist";
// Exported so we can cast it when using domain functions
export type HistoryListItem = HistoryItem & { genres?: string[] };

function normalizeFilter(f?: string | null): InteractionFilter {
  if (f === "likes" || f === "love") return "love";
  if (f === "like") return "like";
  if (f === "watchlist") return "watchlist";
  if (f === "not_watched") return "not_watched";
  if (f === "dislike") return "dislike";
  if (f === "all") return "all";
  return "love";
}

const INTERACTION_FILTERS: Array<{ value: InteractionFilter; label: string }> = [
  { value: "all", label: "All Reactions" },
  { value: "love", label: "Loved" },
  { value: "like", label: "Liked" },
  { value: "watchlist", label: "Watchlist" },
  { value: "not_watched", label: "Skipped" },
  { value: "dislike", label: "Disliked" },
];

export default function YourLikesView({ sessionId, onClose, initialFilter = "love" }: Props) {
  const router = useRouter();
  const { logout } = useSession();
  const [items, setItems] = useState<HistoryListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeMovie, setActiveMovie] = useState<DetailMovie | null>(null);

  // Filters
  const [interactionFilter, setInteractionFilter] = useState<InteractionFilter>(() => normalizeFilter(initialFilter));
  const [genreFilter, setGenreFilter] = useState<string>("all");
  const [languageFilter, setLanguageFilter] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState<string>("");

  useEffect(() => {
    /* eslint-disable-next-line react-hooks/set-state-in-effect */
    setInteractionFilter(normalizeFilter(initialFilter));
  }, [initialFilter]);

  // Instant filter switches from bottom nav or external events
  useEffect(() => {
    const handleFilterChange = (e: Event) => {
      const customEvent = e as CustomEvent<InteractionFilter>;
      if (customEvent.detail) {
        setInteractionFilter(normalizeFilter(customEvent.detail));
      }
    };
    window.addEventListener("cinematch:filter-change", handleFilterChange);
    return () => window.removeEventListener("cinematch:filter-change", handleFilterChange);
  }, []);

  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect */
    const cached = readHistoryCache<HistoryListItem>(sessionId);
    if (cached && cached.length > 0) {
      setItems(cached);
      setLoading(false);
    }
    /* eslint-enable react-hooks/set-state-in-effect */

    let cancelled = false;
    apiGetHistory(sessionId)
      .then((data) => {
        if (cancelled) return;
        setItems(data);
        writeHistoryCache(sessionId, data);
      })
      .catch((err) => {
        if (isSessionExpiredError(err)) {
          logout();
          return;
        }
        console.error(err);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
  }, [logout, sessionId]);

  // Multi-device sync: auto-refetch when user switches tabs or returns to the window
  useEffect(() => {
    const onFocus = () => {
      if (document.visibilityState === "visible") {
        apiGetHistory(sessionId)
          .then((data) => {
            setItems(data);
            writeHistoryCache(sessionId, data);
          })
          .catch(() => { });
      }
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onFocus);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onFocus);
    };
  }, [sessionId]);

  // Extract unique genres and languages from items
  const { genres, languages } = useMemo(() => {
    const genreSet = new Set<string>();
    const langSet = new Set<string>();

    items.forEach((item) => {
      if (item.genres && Array.isArray(item.genres)) {
        item.genres.forEach((g) => genreSet.add(g));
      }
      if (item.primary_genre) {
        genreSet.add(item.primary_genre);
      }
      if (item.original_language) {
        langSet.add(item.original_language);
      }
    });

    return {
      genres: Array.from(genreSet).sort(),
      languages: Array.from(langSet).sort(),
    };
  }, [items]);

  // Apply filters
  const filteredItems = useMemo(() => {
    // The backend returns history in chronological insertion order
    // (onboarding rates, then recommendation rates). Reverse so the most
    // recently rated movie shows first — matches user expectation that
    // "what I just rated" lands at the top of the grid.
    let filtered = items.slice().reverse();

    // Interaction filter
    if (interactionFilter === "watchlist") {
      filtered = filtered.filter((item) => item.rating === "watchlist" || item.is_watchlist);
    } else if (interactionFilter === "all") {
      // All reacted items, excluding unrated synthetic watchlist entries
      filtered = filtered.filter((item) => item.rating !== "watchlist");
    } else {
      filtered = filtered.filter((item) => item.rating === interactionFilter);
    }

    // Search query filter (scoped specifically to watchlist or current collection)
    if (searchQuery.trim()) {
      const q = searchQuery.trim().toLowerCase();
      filtered = filtered.filter((item) => {
        const titleMatch = item.title?.toLowerCase().includes(q);
        const genreMatch =
          item.genres?.some((g) => g.toLowerCase().includes(q)) ||
          item.primary_genre?.toLowerCase().includes(q);
        return Boolean(titleMatch || genreMatch);
      });
    }

    // Genre filter
    if (genreFilter !== "all") {
      filtered = filtered.filter((item) => {
        if (item.genres && Array.isArray(item.genres)) {
          return item.genres.includes(genreFilter);
        }
        if (item.primary_genre) {
          return item.primary_genre === genreFilter;
        }
        return false;
      });
    }

    // Language filter
    if (languageFilter !== "all") {
      filtered = filtered.filter((item) => item.original_language === languageFilter);
    }

    return filtered;
  }, [items, interactionFilter, searchQuery, genreFilter, languageFilter]);

  return (
    <>
      {/* Full Page View */}
      <div
        className="likes-modal-container"
        style={{
          minHeight: "100dvh",
          display: "flex",
          flexDirection: "column",
          background: "var(--color-bg)",
        }}
      >
        {/* Header — shared <PageHeader> component with centered title */}
        <PageHeader
          onBack={onClose}
          hideBackButton={!onClose}
          backAriaLabel="Go back"
          showSearchButton={false}
          showNavTabs
          title={
            <span style={{ display: "inline-flex", alignItems: "center", gap: "8px" }}>
              {interactionFilter === "watchlist" ? "Watchlist" : interactionFilter === "love" ? "Loved Movies" : interactionFilter === "like" ? "Liked Movies" : "Your Collection"}
            </span>
          }
          rightSlot={
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              {/* Wide-desktop search field. Below 1360px the header has no room
                  for it next to the nav capsule; the row under the header
                  (.likes-row-search) takes over. */}
              <div
                className="likes-header-search"
                style={{
                  position: "relative",
                  display: "flex",
                  alignItems: "center",
                  minWidth: "220px",
                }}
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="rgba(255, 255, 255, 0.45)"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  style={{ position: "absolute", left: "12px", pointerEvents: "none" }}
                  aria-hidden
                >
                  <circle cx="11" cy="11" r="8" />
                  <line x1="21" y1="21" x2="16.65" y2="16.65" />
                </svg>
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder={interactionFilter === "watchlist" ? "Search watchlist…" : interactionFilter === "love" || interactionFilter === "like" ? "Search likes…" : "Search collection…"}
                  className="likes-search-input"
                  aria-label="Search your collection"
                  style={{
                    width: "100%",
                    padding: "8px 28px 8px 34px",
                    borderRadius: "10px",
                    border: searchQuery.trim() ? "1px solid rgba(255, 255, 255, 0.32)" : "1px solid rgba(255, 255, 255, 0.12)",
                    background: searchQuery.trim() ? "rgba(255, 255, 255, 0.10)" : "rgba(255, 255, 255, 0.06)",
                    color: "#ffffff",
                    fontSize: "13px",
                    outline: "none",
                  }}
                />
                {searchQuery && (
                  <button
                    type="button"
                    onClick={() => setSearchQuery("")}
                    aria-label="Clear search"
                    style={{
                      position: "absolute",
                      right: "8px",
                      background: "transparent",
                      border: "none",
                      color: "rgba(255, 255, 255, 0.6)",
                      cursor: "pointer",
                      fontSize: "12px",
                      padding: "2px 4px",
                    }}
                  >
                    ✕
                  </button>
                )}
              </div>
              <MobileMenu onLogout={logout} />
            </div>
          }
        />

        {/* Search row under the header — phones and compact desktop
            (<1360px). Standardized to match main search (no iOS auto-zoom). */}
        <div
          className="likes-row-search"
          style={{
            padding: "8px var(--s-header-x) 4px",
            position: "relative",
          }}
        >
          <div style={{ position: "relative", width: "100%" }}>
            <svg
              width="15"
              height="15"
              viewBox="0 0 24 24"
              fill="none"
              stroke="rgba(255, 255, 255, 0.45)"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              style={{ position: "absolute", left: "14px", top: "50%", transform: "translateY(-50%)", pointerEvents: "none" }}
              aria-hidden
            >
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder={interactionFilter === "watchlist" ? "Search watchlist…" : interactionFilter === "love" || interactionFilter === "like" ? "Search likes…" : "Search collection…"}
              className="app-search-input"
              style={{
                width: "100%",
                padding: "9px 36px 9px 38px",
                borderRadius: "12px",
                fontSize: "16px",
                color: "#ffffff",
                boxSizing: "border-box",
                background: searchQuery.trim() ? "rgba(255, 255, 255, 0.10)" : "rgba(28, 30, 36, 0.82)",
                border: searchQuery.trim() ? "1px solid rgba(255, 255, 255, 0.32)" : "1px solid rgba(255, 255, 255, 0.14)",
              }}
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                aria-label="Clear search"
                style={{
                  position: "absolute",
                  right: "10px",
                  top: "50%",
                  transform: "translateY(-50%)",
                  background: "rgba(255, 255, 255, 0.12)",
                  border: "none",
                  borderRadius: "50%",
                  color: "rgba(255, 255, 255, 0.7)",
                  cursor: "pointer",
                  width: "22px",
                  height: "22px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: "11px",
                  padding: 0,
                }}
              >
                ✕
              </button>
            )}
          </div>
        </div>

        {/* Streamlined Filter Bar — Sleek horizontal scroll strip */}
        <div
          className="likes-filters"
          style={{
            display: "flex",
            alignItems: "center",
            gap: "8px",
            overflowX: "auto",
            scrollbarWidth: "none",
            padding: "8px var(--s-header-x) 12px",
            borderBottom: "1px solid rgba(255, 255, 255, 0.06)",
            background: "var(--color-bg)",
          }}
        >

          {/* Reaction / Interaction view (its value is the label) */}
          <FilterPill
            value={interactionFilter}
            onChange={(v) => {
              const val = v as InteractionFilter;
              setInteractionFilter(val);
              router.replace(`/your-likes?filter=${val}`, { scroll: false });
            }}
            options={INTERACTION_FILTERS}
            active={interactionFilter !== "all"}
            ariaLabel="Show"
            alwaysShowValue
          />

          {/* Genre Filter */}
          {genres.length > 0 && (
            <FilterPill
              value={genreFilter}
              onChange={setGenreFilter}
              options={[{ value: "all", label: "All Genres" }, ...genres.map((g) => ({ value: g, label: g }))]}
              ariaLabel="Genre"
            />
          )}

          {/* Language Filter */}
          {languages.length > 0 && (
            <FilterPill
              value={languageFilter}
              onChange={setLanguageFilter}
              options={[{ value: "all", label: "All Languages" }, ...languages.map((l) => ({ value: l, label: languageLabel(l) }))]}
              ariaLabel="Language"
            />
          )}
        </div>

        {/* Content */}
        <div
          className="likes-content"
          style={{
            flex: 1,
            // Reserve room at the bottom so the last grid row clears the
            // floating bottom nav (pill ≈ 72 px + 28 px static lift +
            // safe-area). Without this, the bottom-most cards' titles are
            // hidden behind the nav.
            padding: "24px 24px calc(120px + env(safe-area-inset-bottom))",
            overflowY: "auto",
          }}
        >
          {loading && (
            <div className="likes-grid"
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
                // Same rhythm as Explore: row gap > art-to-caption gap.
                gap: "32px 20px",
              }}
            >
              {Array.from({ length: 12 }).map((_, i) => (
                <div key={i} style={{ borderRadius: "16px", overflow: "hidden" }}>
                  <div
                    className="skeleton-shimmer"
                    style={{ width: "100%", paddingBottom: "150%", borderRadius: "12px" }}
                  />
                  <div style={{ padding: "10px 4px 4px", display: "flex", flexDirection: "column", gap: "6px" }}>
                    <div className="skeleton-shimmer" style={{ height: "13px", width: "85%", borderRadius: "999px" }} />
                    <div className="skeleton-shimmer" style={{ height: "11px", width: "50%", borderRadius: "999px" }} />
                  </div>
                </div>
              ))}
            </div>
          )}

          {!loading && filteredItems.length === 0 && (
            (() => {
              if (searchQuery.trim()) {
                return (
                  <EmptyState
                    tone="search"
                    title="No matching movies"
                    description={`No titles matching "${searchQuery}" found in your ${interactionFilter === "watchlist" ? "watchlist" : "collection"}.`}
                    cta={{
                      kind: "button",
                      label: "Clear search",
                      onClick: () => setSearchQuery(""),
                    }}
                  />
                );
              }
              if (interactionFilter === "watchlist") {
                return (
                  <EmptyState
                    title="Your watchlist is empty"
                    description="Add movies to your watchlist from dashboard or explore to watch them later."
                    cta={{ kind: "link", href: "/explore", label: "Browse Trending" }}
                  />
                );
              }
              if (interactionFilter === "love" || interactionFilter === "like") {
                return (
                  <EmptyState
                    title="No liked movies yet"
                    description="Movies you like or love while browsing will appear here."
                    cta={{ kind: "link", href: "/dashboard", label: "Explore Recommendations" }}
                  />
                );
              }
              const hasFilters =
                interactionFilter !== "all" ||
                genreFilter !== "all" ||
                languageFilter !== "all";
              if (hasFilters) {
                return (
                  <EmptyState
                    title="No matches"
                    description="Try resetting one of the filters above to see more."
                    cta={{
                      kind: "button",
                      label: "Reset filters",
                      onClick: () => {
                        setInteractionFilter("all");
                        setGenreFilter("all");
                        setLanguageFilter("all");
                      },
                    }}
                  />
                );
              }
              return (
                <EmptyState
                  title="Your collection is empty"
                  description="Rate movies you've seen and add titles to your watchlist — they'll show up here."
                  cta={{ kind: "link", href: "/explore", label: "Browse Trending" }}
                />
              );
            })()
          )}

          {!loading && filteredItems.length > 0 && (
            <motion.div
              key={interactionFilter}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ ...spring.smooth, opacity: { duration: 0.22, ease: "easeOut" } }}
              className="likes-grid"
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))",
                // Same rhythm as Explore: row gap > art-to-caption gap.
                gap: "32px 20px",
              }}
            >
              {filteredItems.map((item) => (
                <div
                  key={item.tmdb_id}
                  onClick={() => {
                    setActiveMovie(toDetailMovie({ ...item, id: item.tmdb_id }));
                  }}
                  style={{ cursor: "pointer" }}
                >
                  <MovieCard
                    movie={{ ...item, id: item.tmdb_id }}
                    compact
                    userRating={
                      item.rating === "love" || item.rating === "like" || item.rating === "dislike"
                        ? item.rating
                        : null
                    }
                    isWatchlist={Boolean(item.is_watchlist || item.rating === "watchlist")}
                  />
                </div>
              ))}
            </motion.div>
          )}
        </div>
      </div>

      {activeMovie && (
        <MovieDetailModal
          isOpen={activeMovie !== null}
          onClose={() => setActiveMovie(null)}
          movie={activeMovie}
          sessionId={sessionId}
          onAction={async (action) => {
            const targetId = activeMovie.id || activeMovie.tmdb_id!;
            setItems((prev) => {
              let next: HistoryListItem[];
              if (action === "remove") {
                next = prev.filter((it) => it.tmdb_id !== targetId);
              } else if (action === "remove_watchlist") {
                next = prev
                  .map((it) => {
                    if (it.tmdb_id === targetId) {
                      if (it.rating === "love" || it.rating === "like" || it.rating === "dislike") {
                        return { ...it, is_watchlist: false };
                      }
                      return null;
                    }
                    return it;
                  })
                  .filter(Boolean) as HistoryListItem[];
              } else if (action === "remove_rating") {
                next = prev
                  .map((it) => {
                    if (it.tmdb_id === targetId) {
                      if (it.is_watchlist) {
                        return { ...it, rating: "watchlist", is_watchlist: true };
                      }
                      return null;
                    }
                    return it;
                  })
                  .filter(Boolean) as HistoryListItem[];
              } else if (action === "watchlist") {
                const found = prev.some((it) => it.tmdb_id === targetId);
                if (found) {
                  next = prev.map((it) =>
                    it.tmdb_id === targetId ? { ...it, is_watchlist: true } : it
                  );
                } else {
                  next = [
                    ...prev,
                    {
                      tmdb_id: targetId,
                      title: activeMovie.title,
                      poster_path: activeMovie.poster_path,
                      rating: "watchlist",
                      is_watchlist: true,
                      context: "recommendation",
                      year: typeof activeMovie.year === "number" ? activeMovie.year : undefined,
                      original_language: activeMovie.original_language,
                      primary_genre: activeMovie.primary_genre,
                      genres: activeMovie.genres,
                    },
                  ];
                }
              } else {
                // "love" | "like" | "dislike"
                const found = prev.some((it) => it.tmdb_id === targetId);
                if (found) {
                  next = prev.map((it) =>
                    it.tmdb_id === targetId ? { ...it, rating: action } : it
                  );
                } else {
                  next = [
                    ...prev,
                    {
                      tmdb_id: targetId,
                      title: activeMovie.title,
                      poster_path: activeMovie.poster_path,
                      rating: action,
                      is_watchlist: Boolean(activeMovie.isWatchlist),
                      context: "recommendation",
                      year: typeof activeMovie.year === "number" ? activeMovie.year : undefined,
                      original_language: activeMovie.original_language,
                      primary_genre: activeMovie.primary_genre,
                      genres: activeMovie.genres,
                    },
                  ];
                }
              }
              writeHistoryCache(sessionId, next);
              return next;
            });

            // Persist + reconcile against the server in the background.
            try {
              await apiRecommendationAction(sessionId, targetId, action);
              const data = await apiGetHistory(sessionId);
              setItems(data);
              writeHistoryCache(sessionId, data);
            } catch (e) {
              console.error(e);
            }
          }}
          onMovieSelect={(mov) => setActiveMovie(mov)}
        />
      )}

      <style>{`
        @media (max-width: 640px) {
          .likes-modal-container {
            margin: 0 !important;
            border-radius: 0 !important;
          }
          .likes-header {
            padding: 14px 16px !important;
            border-radius: 0 !important;
          }
          .likes-filters {
            padding: 8px 16px 12px !important;
            gap: 8px !important;
            flex-wrap: nowrap !important;
            overflow-x: auto !important;
            -webkit-overflow-scrolling: touch;
            scrollbar-width: none;
          }
          .likes-filters::-webkit-scrollbar {
            display: none;
          }
          .likes-filter-sep {
            display: none;
          }
          .likes-content {
            padding: 16px 16px calc(120px + env(safe-area-inset-bottom)) !important;
          }
          .likes-grid {
            grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
            gap: 22px 10px !important;
          }
        }
      `}</style>
    </>
  );
}
