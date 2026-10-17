"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useRouter } from "next/navigation";

import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "framer-motion";
import { spring } from "@/lib/motion";

import HeroCarousel from "@/components/dashboard/HeroCarousel";
import { ShelfRow, type QuickAction } from "@/components/dashboard/ShelfRow";
import { DashTopbar } from "@/components/dashboard/DashTopbar";
import { deriveTaste } from "@/lib/taste";
import type { HeroPalette } from "@/lib/heroPalette";
import CollectionOverlay, { type Collection } from "@/components/dashboard/CollectionOverlay";
import { awardRecommendation, buildAwardShelf, buildShelves, type AwardRailItem, type Shelf } from "@/components/dashboard/shelves";
import { fetchAwardRail } from "@/lib/awards";
import EmptyState from "@/components/ui/EmptyState";
import { useSession } from "@/context/SessionContext";
import type { DetailMovie } from "@/components/modals/MovieDetailModal";
import { prefetchBackdrops } from "@/lib/usePoster";

import MobileMenu from "@/components/MobileMenu";
import {
  type Recommendation,
  type UserSession,
} from "@/lib/api";
// Layered imports — presentation depends on domain abstractions (LoD, DIP)
import { useRecommendations } from "@/hooks/useRecommendations";
import { recommendationId } from "@/domain/types/movie";
import { getRegion } from "@/domain/services/sessionSelectors";
import { useMounted } from "@/lib/useMounted";
import MovieDetailModal from "@/components/modals/MovieDetailModal";
import { hasSeenTutorial } from "@/components/TutorialOverlay";

interface Props {
  session: UserSession;
  onSessionUpdate: (s: UserSession) => void;
  onBackToOnboarding: () => void;
  onLogout: () => void;
}

function toDetailMovie(movie: Recommendation): DetailMovie {
  return { ...movie };
}

export default function RecommendationsView({
  session,
  onSessionUpdate,
  onBackToOnboarding,
  onLogout,
}: Props) {
  const router = useRouter();
  const mounted = useMounted();

  const {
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
    handleAction,
    loadMoreForCollection,
    refresh,
  } = useRecommendations(session, onSessionUpdate, onLogout);

  // Track the OPEN shelf by id, not by snapshot: the collection is derived
  // from live shelves below, so a skip/like inside the detail modal (which
  // removes the movie from stacks) updates the overlay grid in real time
  const [activeMovie, setActiveMovie] = useState<DetailMovie | null>(null);
  const [activeCollection, setActiveCollection] = useState<Collection | null>(null);

  // Route-based navigation for sub-pages. Stable identities so the memoized
  // top bar doesn't re-render with every dashboard state change.
  const openYourLikes = useCallback(() => router.push("/your-likes"), [router]);
  const openWatchlist = useCallback(() => router.push("/your-likes?filter=all"), [router]);
  const openSearch = useCallback(() => router.push("/search"), [router]);
  const { openPreferences, openTutorial } = useSession();
  const openPrefs = useCallback(() => openPreferences(), [openPreferences]);

  // "/" jumps to search from anywhere on the dashboard (a common desktop
  // shortcut on large web apps); ignored while typing.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.metaKey || e.ctrlKey || e.altKey) return;
      const t = e.target as HTMLElement | null;
      if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      e.preventDefault();
      openSearch();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [openSearch]);


  useEffect(() => {
    if (!mounted || loading || initialLoad) return;
    if (!session?.onboarding_complete) return;
    if (!session?.user_id) return;

    // Check if user just completed onboarding in this session
    const justOnboarded =
      typeof window !== "undefined" &&
      sessionStorage.getItem("cinematch_just_onboarded") === "1";
    if (!justOnboarded) return;

    // Clear flag immediately so it never auto-triggers again in this session
    try {
      sessionStorage.removeItem("cinematch_just_onboarded");
    } catch { }

    if (hasSeenTutorial(session.user_id)) return;

    const t = setTimeout(() => openTutorial(), 600);
    return () => clearTimeout(t);
  }, [mounted, loading, initialLoad, session?.onboarding_complete, session?.user_id, openTutorial]);



  const taste = useMemo(() => deriveTaste(history), [history]);
  const { shelves: recShelves, heroMovies } = useMemo(
    () => buildShelves(stacks, preferences, trendingHero, seenMovieIds, anchorRails, taste),
    [stacks, preferences, trendingHero, seenMovieIds, anchorRails, taste]
  );

  // Load awards a page at a time. The cursor counts Wikidata candidates,
  // including any without TMDB details, so no later winner is skipped.
  const [awardItems, setAwardItems] = useState<AwardRailItem[] | null>(null);
  const [awardFirstPageLength, setAwardFirstPageLength] = useState(0);
  const [awardNextOffset, setAwardNextOffset] = useState<number | null>(null);
  const [awardLoadingMore, setAwardLoadingMore] = useState(false);
  const awardCursorRef = useRef<number | null>(null);
  const awardRequestRef = useRef<Promise<AwardRailItem[] | null> | null>(null);
  useEffect(() => {
    let cancelled = false;
    fetchAwardRail()
      .then((page) => {
        if (cancelled) return;
        setAwardItems(page.results);
        setAwardFirstPageLength(page.results.length);
        setAwardNextOffset(page.nextOffset);
        awardCursorRef.current = page.nextOffset;
      })
      .catch(() => { });
    return () => { cancelled = true; };
  }, []);
  const loadMoreAwardItems = useCallback((): Promise<AwardRailItem[] | null> => {
    if (awardRequestRef.current) return awardRequestRef.current;
    const offset = awardCursorRef.current;
    if (offset === null) return Promise.resolve(null);
    setAwardLoadingMore(true);
    const request = fetchAwardRail(offset)
      .then((page) => {
        awardCursorRef.current = page.nextOffset;
        setAwardNextOffset(page.nextOffset);
        setAwardItems((current) => [...(current ?? []), ...page.results]);
        return page.results.length || page.nextOffset !== null ? page.results : null;
      })
      .finally(() => {
        awardRequestRef.current = null;
        setAwardLoadingMore(false);
      });
    awardRequestRef.current = request;
    return request;
  }, []);
  const shelves = useMemo(() => {
    const award = awardItems ? buildAwardShelf(awardItems, preferences, seenMovieIds, awardFirstPageLength) : null;
    if (!award || recShelves.length === 0) return recShelves;
    const at = Math.min(4, recShelves.length);
    return [...recShelves.slice(0, at), award, ...recShelves.slice(at)];
  }, [recShelves, awardItems, awardFirstPageLength, preferences, seenMovieIds]);

  // Eagerly prefetch horizontal backdrops for the Hero Carousel
  useEffect(() => {
    if (heroMovies.length) {
      prefetchBackdrops(heroMovies);
    }
  }, [heroMovies]);

  const openMovieDetail = useCallback(
    (m: Recommendation) => setActiveMovie(toDetailMovie(m)),
    []
  );

  // Stable callbacks for the "See all" overlay (it must never get a new one
  // per render; see its back-handler comment).
  const closeCollection = useCallback(() => setActiveCollection(null), [setActiveCollection]);
  const loadMoreActiveCollection = useCallback(
    async () => {
      if (!activeCollection) return null;
      if (activeCollection.id === "award-winners") {
        const more = await loadMoreAwardItems();
        return more?.map(awardRecommendation) ?? null;
      }
      return loadMoreForCollection(activeCollection);
    },
    [activeCollection, loadMoreForCollection, loadMoreAwardItems]
  );

  const openShelfCollection = useCallback((shelf: Shelf) => {
    setActiveCollection({
      id: shelf.id,
      title: shelf.title,
      subtitle: shelf.subtitle,
      movies: shelf.fullMovies ?? shelf.movies,
    });
  }, [setActiveCollection]);

  // Shelf/hero quick actions are a subset of RecommendationAction. Visual
  // feedback (the emoji burst) is fired at the button itself.
  const handleQuickAction = useCallback(
    (movie: Recommendation, action: QuickAction) => {
      void handleAction(movie, action);
    },
    [handleAction]
  );


  // ── Rail analytics (#10): buffered exposure/action telemetry per shelf.
  // Batched flush every 10 events or on tab-hide; fire-and-forget — analytics
  // must never block or break the recommendation path.
  const railEventsRef = useRef<
    { shelf_id: string; tmdb_id: number; action: string; position: number; ts: number }[]
  >([]);
  const sessionSid = session?.session_id ?? "";
  const flushRailEvents = useCallback(() => {
    if (!railEventsRef.current.length || !sessionSid) return;
    const events = railEventsRef.current.splice(0);
    try {
      // keepalive lets the batch survive tab close; same-origin → Next proxy.
      void fetch("/api/analytics/rail", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionSid, events }),
        keepalive: true,
      }).catch(() => { });
    } catch { /* analytics is best-effort */ }
  }, [sessionSid]);
  useEffect(() => {
    const onVis = () => {
      if (document.visibilityState === "hidden") flushRailEvents();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, [flushRailEvents]);
  const trackRailEvent = useCallback(
    (shelf: Shelf, movie: Recommendation, action: string) => {
      railEventsRef.current.push({
        shelf_id: shelf.id,
        tmdb_id: recommendationId(movie),
        action,
        position: shelf.movies.findIndex((m) => recommendationId(m) === recommendationId(movie)),
        ts: Date.now() / 1000,
      });
      if (railEventsRef.current.length >= 10) flushRailEvents();
    },
    [flushRailEvents]
  );

  // Stable across renders so memo(ShelfRow) actually skips untouched rails.
  const handleShelfOpenMovie = useCallback(
    (m: Recommendation, shelf: Shelf) => {
      trackRailEvent(shelf, m, "open");
      openMovieDetail(m);
    },
    [trackRailEvent, openMovieDetail]
  );
  const handleShelfQuickAction = useCallback(
    (m: Recommendation, a: QuickAction, shelf: Shelf) => {
      trackRailEvent(shelf, m, a);
      handleQuickAction(m, a);
    },
    [trackRailEvent, handleQuickAction]
  );
  const handleHeroAction = useCallback(
    (m: Recommendation, a: QuickAction) => handleQuickAction(m, a),
    [handleQuickAction]
  );
  const handleHeroWatchlist = useCallback(
    (m: Recommendation) => handleQuickAction(m, "watchlist"),
    [handleQuickAction]
  );
  const handleHeroLike = useCallback(
    (m: Recommendation) => handleQuickAction(m, "like"),
    [handleQuickAction]
  );

  // Hero ambient underglow — colours are written straight to the layer so a
  // slide change never re-renders the dashboard.
  const ambientRef = useRef<HTMLDivElement>(null);
  const applyPalette = useCallback((p: HeroPalette | null) => {
    const el = ambientRef.current;
    if (!el) return;
    if (!p) {
      el.classList.remove("is-on");
      return;
    }
    // Kept faint on purpose: a tint the eye registers, not a colour wash.
    el.style.setProperty("--hero-tint-1", `rgb(${p.primary.join(" ")} / 0.15)`);
    el.style.setProperty("--hero-tint-2", `rgb(${p.secondary.join(" ")} / 0.09)`);
    el.classList.add("is-on");
  }, []);

  const showSkeleton = loading && movies.length === 0;
  const showEmpty = !loading && movies.length === 0;

  const accountMenu = useMemo(
    () => (
      <MobileMenu
        onLogout={onLogout}
        onReset={onBackToOnboarding}
        onPreferences={openPrefs}
        onYourLikes={openYourLikes}
        onWatchlist={openWatchlist}
      />
    ),
    [onLogout, onBackToOnboarding, openPrefs, openYourLikes, openWatchlist]
  );

  return (
    <div
      className="dash-root"
      style={{
        minHeight: "100dvh",
        display: "flex",
        flexDirection: "column",
        fontFamily: "var(--font-sans)",
      }}
    >
      <a href="#dash-main" className="skip-link">Skip to recommendations</a>

      <DashTopbar
        onPreferences={openPrefs}
        onWatchlist={openWatchlist}
        onSearch={openSearch}
        accountMenu={accountMenu}
      />

      {showSkeleton ? (
        /* ── Loading skeleton — mirrors the real layout so the swap-in
              doesn't shift the eye. ── */
        <div aria-busy="true" aria-label="Loading recommendations">
          <div className="skeleton-shimmer dash-hero-skel" />
          {[0, 1, 2, 3].map((i) => (
            <section key={i} className="shelf-section">
              <div className="shelf-header">
                <div>
                  <div className="skeleton-shimmer" style={{ height: 11, width: 110, borderRadius: 999, marginBottom: 8 }} />
                  <div className="skeleton-shimmer" style={{ height: 22, width: i === 0 ? 210 : i === 1 ? 180 : 160, borderRadius: 999 }} />
                </div>
              </div>
              <div className="hide-scrollbar" style={{ display: "flex", gap: "var(--rail-gap)", overflow: "hidden", padding: "6px var(--rail-x) 16px" }}>
                {Array.from({ length: 9 }).map((_, j) => (
                  <div key={j} className="dash-skel-card" style={{ width: "var(--poster-w)" }}>
                    <div className="skeleton-shimmer skeleton-grain" style={{ aspectRatio: "2 / 3", borderRadius: "var(--radius-poster)" }} />
                    <div style={{ marginTop: 14 }}>
                      <div className="skeleton-shimmer" style={{ height: 14, width: "85%", borderRadius: 4, marginBottom: 6 }} />
                      <div className="skeleton-shimmer" style={{ height: 11, width: "55%", borderRadius: 4 }} />
                    </div>
                  </div>
                ))}
              </div>
            </section>
          ))}
        </div>
      ) : (
        <>
          <h1 className="sr-only">Your recommendations</h1>
          {!showEmpty && <div ref={ambientRef} className="hero-ambient" aria-hidden />}
          {!showEmpty && (
            <HeroCarousel
              movies={heroMovies}
              seenIds={seenMovieIds}
              onOpenDetail={openMovieDetail}
              onWatchlist={handleHeroWatchlist}
              onLike={handleHeroLike}
              onAction={handleHeroAction}
              onPalette={applyPalette}
            />
          )}

          <main
            id="dash-main"
            tabIndex={-1}
            className="app-container"
            style={{
              width: "100%",
              paddingBottom: 16,
              position: "relative",
              zIndex: 1,
            }}
          >
            {shelves.map((shelf, i) => (
              <ShelfRow
                key={shelf.id}
                shelf={shelf}
                index={i}
                priority={i === 0}
                onOpenMovie={handleShelfOpenMovie}
                onOpenShelf={openShelfCollection}
                onQuickAction={handleShelfQuickAction}
                onLoadMore={shelf.id === "award-winners" ? loadMoreAwardItems : undefined}
                hasMore={shelf.id === "award-winners" && awardNextOffset !== null}
                loadingMore={shelf.id === "award-winners" && awardLoadingMore}
              />
            ))}

            {showEmpty && (
              <div style={{ padding: "10dvh var(--rail-x)" }}>
                <EmptyState
                  title={initialLoad ? "Warming up your slate…" : "Nothing to show right now"}
                  description={
                    initialLoad
                      ? "We're assembling recommendations tuned to your taste."
                      : "Your rails ran dry or something hiccuped upstream. A retry usually fixes it."
                  }
                  cta={{
                    kind: "button",
                    label: "Reload recommendations",
                    onClick: () => refresh(),
                  }}
                />
              </div>
            )}

          </main>
        </>
      )}

      {/* See-all overlay */}
      <AnimatePresence>
        {activeCollection && (
          <CollectionOverlay
            key={"collection-" + activeCollection.id}
            collection={activeCollection}
            onBack={closeCollection}
            onMovieClick={openMovieDetail}
            onQuickAction={handleQuickAction}
            onLoadMore={loadMoreActiveCollection}
            seenIds={seenMovieIds}
          />
        )}
      </AnimatePresence>

      {/* Updating-taste-profile indicator — small non-blocking glass pill;
          the dashboard stays fully interactive during a rebuild. */}
      {mounted && createPortal(
        <AnimatePresence>
          {isUpdating && (
            <motion.div
              initial={{ opacity: 0, y: -12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -12 }}
              transition={{ ...spring.snappy, opacity: { duration: 0.2, ease: "easeOut" } }}
              role="status"
              aria-live="polite"
              style={{
                position: "fixed",
                left: "50%",
                // Top-centre HUD slot: the bottom of the screen belongs to
                // toasts and the tab bar, so status never stacks on them.
                top: "calc(68px + var(--safe-top))",
                translate: "-50% 0",
                zIndex: 90,
                display: "inline-flex",
                alignItems: "center",
                gap: "10px",
                padding: "10px 14px 10px 12px",
                borderRadius: "999px",
                background: "rgba(20, 22, 28, 0.78)",
                backdropFilter: "blur(28px) saturate(1.6)",
                WebkitBackdropFilter: "blur(28px) saturate(1.6)",
                border: "1px solid rgba(255,255,255,0.10)",
                boxShadow: "0 12px 36px rgba(0,0,0,0.45), 0 1px 0 rgba(255,255,255,0.10) inset",
                pointerEvents: "none", // explicitly never block interaction
              }}
            >
              <motion.span
                animate={{ y: [0, -3, 0] }}
                transition={{ repeat: Infinity, duration: 0.9, ease: "easeInOut" }}
                style={{ fontSize: "18px", display: "inline-flex" }}
              >
                🍿
              </motion.span>
              <span
                style={{
                  color: "white",
                  fontSize: "13px",
                  fontWeight: 500,
                  letterSpacing: "-0.01em",
                  whiteSpace: "nowrap",
                }}
              >
                Updating taste profile…
              </span>
            </motion.div>
          )}
        </AnimatePresence>,
        document.body
      )}

      {/* Movie Details Modal */}
      <MovieDetailModal
        isOpen={!!activeMovie}
        onClose={() => setActiveMovie(null)}
        movie={activeMovie}
        sessionId={session.session_id}
        userRegion={getRegion(session) ?? null}
        onAction={(action) => {
          if (activeMovie) {
            handleAction(activeMovie, action);
          }
        }}
        onMovieSelect={(m) => setActiveMovie(m)}
      />
    </div>
  );
}
