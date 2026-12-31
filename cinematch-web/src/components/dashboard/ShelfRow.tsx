"use client";

/**
 * Dashboard shelving system.
 */

import { memo, useCallback, useEffect, useRef, useState, type SyntheticEvent } from "react";
import { motion, AnimatePresence, useReducedMotion } from "framer-motion";
import { spring, springTiming } from "@/lib/motion";
import { createPortal } from "react-dom";
import { useMounted } from "@/lib/useMounted";

import { languageLabel, recommendationId, tmdbSrcSet, type Recommendation } from "@/lib/api";
import { usePoster, useBackdrop } from "@/lib/usePoster";
import { useInViewOnce } from "@/lib/useInView";
import type { Shelf } from "./shelves";
import { AwardPill, Score } from "@/design-system/components/Score";
import HoverPreview from "./HoverPreview";
import { PosterCaption, PosterQuickActions, ReactionTray, formatRuntime, react, type QuickAction } from "@/components/PosterCaption";
import { useAward } from "@/lib/awards";
import { useImdbRating } from "@/lib/imdbRatings";

export type { QuickAction };

interface ShelfRowProps {
  shelf: Shelf;
  index: number;
  /** First visible shelf renders images eagerly (LCP candidate). */
  priority?: boolean;
  /** Receive the shelf too, so the parent can pass one stable callback for
   *  every rail instead of a fresh closure per rail (which defeated memo). */
  onOpenMovie: (movie: Recommendation, shelf: Shelf) => void;
  onOpenShelf: (shelf: Shelf) => void;
  onQuickAction: (movie: Recommendation, action: QuickAction, shelf: Shelf) => void;
  onLoadMore?: () => Promise<unknown>;
  hasMore?: boolean;
  loadingMore?: boolean;
}

/* ─── Section header ──────────────────────────────────────────────── */

/** The rail's full spoken name: "Because you liked Twin Peaks". */
function railName(shelf: Shelf): string {
  return shelf.lead ? `${shelf.lead} ${shelf.title}` : shelf.title;
}

function SectionHeader({ shelf, onSeeAll }: { shelf: Shelf; onSeeAll: () => void }) {
  const canSeeAll = !shelf.hideSeeAll;

  return (
    <div className="shelf-header">
      <div style={{ minWidth: 0 }}>
        {shelf.eyebrow && (
          <span className="shelf-eyebrow">{shelf.eyebrow}</span>
        )}
        <h3
          className="heading-section shelf-title"
          onClick={canSeeAll ? onSeeAll : undefined}
          style={{
            cursor: canSeeAll ? "pointer" : "default",
            display: "inline-flex",
            alignItems: "center",
            gap: "8px",
          }}
          role={canSeeAll ? "button" : undefined}
          tabIndex={canSeeAll ? 0 : undefined}
          onKeyDown={canSeeAll ? (e) => { if (e.key === "Enter" || e.key === " ") onSeeAll(); } : undefined}
        >
          <span>
            {shelf.lead && <span className="shelf-title-lead">{shelf.lead} </span>}
            {shelf.title}
          </span>
          {canSeeAll && (
            <span
              className="shelf-title-chevron"
              style={{ fontSize: "14px", display: "inline-flex", alignItems: "center", opacity: 0.6, transition: "transform 200ms ease, opacity 200ms ease" }}
            >
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round">
                <polyline points="9 18 15 12 9 6" />
              </svg>
            </span>
          )}
        </h3>
      </div>
      {canSeeAll && (
        <button
          type="button"
          className="glass-pill shelf-see-all"
          onClick={onSeeAll}
          aria-label={`See all ${railName(shelf)}`}
        >
          <span>See all</span>
          <svg
            width="11"
            height="11"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.6"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden
            style={{ display: "inline-block", flexShrink: 0 }}
          >
            <polyline points="9 6 15 12 9 18" />
          </svg>
        </button>
      )}
    </div>
  );
}

/* ─── Poster card ─────────────────────────────────────────────────── */

const PosterCard = memo(function PosterCard({
  movie,
  rank,
  priority,
  prefetch,
  landscape = false,
  onOpen,
  onQuickAction,
}: {
  movie: Recommendation;
  rank?: number;
  priority?: boolean;
  /** Rails control artwork loading for the whole row; grids omit this. */
  prefetch?: boolean;
  /** 16:9 backdrop card (the Top 10 row): ten portrait posters left most of
   *  a wide screen empty, ten wide cards always fill the rail. */
  landscape?: boolean;
  onOpen: (movie: Recommendation) => void;
  onQuickAction?: (movie: Recommendation, action: QuickAction) => void;
}) {
  const tmdbId = recommendationId(movie);
  const cardRef = useRef<HTMLDivElement>(null);
  // Only grid cards observe themselves. Rail cards warm together, so a swipe
  // never triggers individual visibility updates and artwork lookups.
  const nearViewport = useInViewOnce(cardRef, "400px", prefetch === undefined);
  const wanted = !!priority || nearViewport || !!prefetch;
  const poster = usePoster(movie.poster_path, tmdbId, "w342", movie.original_language, wanted);
  // Portrait cards use the landscape backdrop only for the desktop hover
  // preview, so it is fetched when the pointer arrives (racing the 700ms
  // open delay). Landscape cards show it, so they fetch it like the poster.
  const [previewArmed, setPreviewArmed] = useState(false);
  const backdrop = useBackdrop(movie.backdrop_path, tmdbId, "w780", previewArmed || (landscape && wanted));
  const previewImage = backdrop.src || poster;
  // No backdrop at all: the poster, centred on a blurred copy of itself.
  // Only once the lookup has run (an off-screen card hasn't asked yet).
  const landscapeFallback = landscape && wanted && !backdrop.src && !backdrop.loading;
  const cardImage = landscape ? backdrop.src || poster : poster;
  const imdb = useImdbRating(tmdbId, movie.imdb_rating, wanted);
  const award = useAward(tmdbId);
  const [isHovered, setIsHovered] = useState(false);
  const [imgLoaded, setImgLoaded] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number; width: number } | null>(null);
  const hoverTimerRef = useRef<NodeJS.Timeout | null>(null);
  const mounted = useMounted();

  const handleMouseEnter = () => {
    if (typeof window !== "undefined" && window.innerWidth >= 1200 && window.matchMedia("(hover: hover)").matches) {
      setPreviewArmed(true);
      hoverTimerRef.current = setTimeout(() => {
        if (cardRef.current) {
          const rect = cardRef.current.getBoundingClientRect();
          // Suppress if the card is under or near the navigation arrow zones
          if (rect.left < 80 || rect.right > window.innerWidth - 80) {
            return;
          }
          const targetW = 340;
          const targetH = 345;
          const computedLeft = Math.max(
            16,
            Math.min(window.innerWidth - targetW - 16, rect.left + rect.width / 2 - targetW / 2)
          );
          // Center vertically on hovered card, then safely clamp to viewport top/bottom
          let computedTop = rect.top + rect.height / 2 - targetH / 2;
          computedTop = Math.max(16, Math.min(window.innerHeight - targetH - 16, computedTop));
          setCoords({ top: computedTop, left: computedLeft, width: targetW });
          setIsHovered(true);
        }
      }, 700);
    }
  };

  const handleMouseLeave = () => {
    if (hoverTimerRef.current) {
      clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    setIsHovered(false);
    setCoords(null);
  };

  // When user enters the action buttons area (Rate / Watchlist), immediately disable/cancel preview popup
  const handleActionsMouseEnter = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (hoverTimerRef.current) {
      clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    setIsHovered(false);
  };

  // Close preview immediately on scroll
  useEffect(() => {
    if (!isHovered) return;
    const handleScroll = () => {
      handleMouseLeave();
    };
    window.addEventListener("scroll", handleScroll, { passive: true, capture: true });
    return () => window.removeEventListener("scroll", handleScroll, { capture: true });
  }, [isHovered]);

  const handleOpen = () => {
    onOpen(movie);
  };

  const handleQuick = (action: QuickAction) => {
    handleMouseLeave();
    onQuickAction?.(movie, action);
  };

  const year = yearLabel(movie);
  const runtime = formatRuntime(movie.runtime);

  return (
    <div
      ref={cardRef}
      className={`shelf-card-wrap${landscape ? " shelf-card-wrap--landscape" : ""}`}
      style={{ position: "relative" }}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
    >
      {/* Pointer clicks anywhere on the card land here; keyboard activation
          of the hit button below bubbles up to it too. */}
      <div className="shelf-card" onClick={handleOpen}>
        {/* Whole-card focus target. A real <button> (not a role="button" div
            wrapping other buttons) keeps the quick actions reachable as
            siblings and avoids nested-interactive a11y violations. */}
        <button
          type="button"
          className="card-hit"
          data-press="off"
          aria-label={`${movie.title}${year ? ` (${year})` : ""} — open details`}
        />
        <div className={`shelf-poster-box${landscape ? " shelf-poster-box--landscape" : ""}${imgLoaded ? " is-loaded" : ""}`}>
          {rank != null && (
            <span className="shelf-rank-num" aria-hidden>{rank}</span>
          )}

          {landscapeFallback && (
            <img src={poster} alt="" aria-hidden className="shelf-landscape-blur" draggable={false} />
          )}
          <img
            src={cardImage}
            alt=""
            className={landscapeFallback ? "shelf-landscape-poster" : undefined}
            // Posters render ≤185 CSS px wide: 1x screens take w185.
            srcSet={landscape && !landscapeFallback ? undefined : tmdbSrcSet(cardImage, [185, 342])}
            sizes={landscape && !landscapeFallback ? undefined : "185px"}
            width={landscape && !landscapeFallback ? 780 : 342}
            height={landscape && !landscapeFallback ? 439 : 513}
            loading={priority || prefetch ? "eager" : "lazy"}
            fetchPriority={priority ? "high" : undefined}
            decoding="async"
            draggable={false}
            onLoad={() => setImgLoaded(true)}
            style={{
              opacity: imgLoaded ? 1 : 0,
              transition: "opacity 260ms ease, transform 320ms cubic-bezier(0.22, 1, 0.36, 1)",
            }}
            onError={(e) => {
              setImgLoaded(true);
              const target = e.currentTarget;
              if (!target.src.endsWith("/poster_placeholder.svg")) {
                target.removeAttribute("srcset"); // srcset would win over src
                target.src = "/poster_placeholder.svg";
              }
            }}
          />
          {award && <AwardPill award={award.award} year={award.year} />}

          {onQuickAction && (
            <PosterQuickActions title={movie.title} onAction={handleQuick} onMouseEnter={handleActionsMouseEnter} />
          )}
        </div>

        <PosterCaption
          title={movie.title}
          rating={imdb}
          facts={[year, movie.original_language ? languageLabel(movie.original_language) : "", runtime]}
          reason={movie.cardReason}
        />
      </div>

      {mounted && isHovered && coords && createPortal(
        <AnimatePresence>
          <HoverPreview
            movie={movie}
            coords={coords}
            image={previewImage}
            imdb={imdb}
            award={award}
            rank={rank}
            year={year}
            runtime={runtime}
            onOpen={() => { handleMouseLeave(); onOpen(movie); }}
            onQuick={onQuickAction ? handleQuick : undefined}
            onEnter={() => {
              if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current);
              setIsHovered(true);
            }}
            onLeave={handleMouseLeave}
          />
        </AnimatePresence>,
        document.body
      )}
    </div>
  );
});

function yearLabel(m: Recommendation): string {
  const y = typeof m.year === "number" ? m.year : parseInt(String(m.year ?? ""), 10);
  return Number.isFinite(y) && y > 0 ? String(y) : "";
}

/* ─── Spotlight card ──────────────────────────────────────────────── */

const SpotlightCard = memo(function SpotlightCard({
  movie,
  priority,
  prefetch = false,
  onOpen,
  onQuickAction,
}: {
  movie: Recommendation;
  priority?: boolean;
  prefetch?: boolean;
  onOpen: (movie: Recommendation) => void;
  onQuickAction: (movie: Recommendation, action: QuickAction) => void;
}) {
  const wanted = priority || prefetch;
  // Cards are ≤430px wide: w780 covers 2x DPR. ("original" was multi-MB.)
  const backdrop = useBackdrop(movie.backdrop_path, recommendationId(movie), "w780", wanted);
  const poster = usePoster(movie.poster_path, recommendationId(movie), "w342", movie.original_language, wanted);
  const hasBackdrop = !!backdrop.src;
  const imdb = useImdbRating(recommendationId(movie), movie.imdb_rating, wanted);
  const award = useAward(recommendationId(movie));
  const runtime = formatRuntime(movie.runtime);
  const blurb = movie.reason?.trim() || movie.overview || "";

  return (
    <div className="spotlight-card" onClick={() => onOpen(movie)}>
      <button
        type="button"
        className="card-hit"
        data-press="off"
        aria-label={`${movie.title} — open details`}
      />
      <div className="spotlight-art">
        {hasBackdrop ? (
          <img
            src={backdrop.src!}
            alt=""
            width={780}
            height={439}
            loading={priority || prefetch ? "eager" : "lazy"}
            fetchPriority={priority ? "high" : undefined}
            decoding="async"
            draggable={false}
          />
        ) : (
          <div className="spotlight-fallback">
            <img
              src={poster}
              alt=""
              className="spotlight-fallback-blur"
              aria-hidden
              loading={wanted ? "eager" : "lazy"}
              decoding="async"
              draggable={false}
              onError={(e) => {
                const target = e.currentTarget;
                if (!target.src.endsWith("/poster_placeholder.svg")) {
                  target.src = "/poster_placeholder.svg";
                }
              }}
            />
            <img
              src={poster}
              alt={movie.title}
              className="spotlight-fallback-poster"
              loading={wanted ? "eager" : "lazy"}
              decoding="async"
              draggable={false}
              onError={(e) => {
                const target = e.currentTarget;
                if (!target.src.endsWith("/poster_placeholder.svg")) {
                  target.src = "/poster_placeholder.svg";
                }
              }}
            />
          </div>
        )}
        <div className="spotlight-scrim" aria-hidden />
        {award && <AwardPill award={award.award} year={award.year} size="md" />}
      </div>

      <div className="spotlight-body">
        <h4 className="spotlight-title">{movie.title}</h4>
        <div className="spotlight-meta">
          {yearLabel(movie) && <span>{yearLabel(movie)}</span>}
          {movie.original_language && <span>{languageLabel(movie.original_language)}</span>}
          {runtime && <span>{runtime}</span>}
          {imdb && <Score source="imdb" value={imdb} size="sm" />}
        </div>
        {blurb && <p className="spotlight-blurb">{blurb}</p>}
      </div>

      <div className="spotlight-actions" style={{ display: "flex", alignItems: "center", gap: "10px" }}>
        <div className="shelf-reaction-group">
          <ReactionTray title={movie.title} onAction={(a) => onQuickAction(movie, a)} />

          <button
            type="button"
            className="glass-pill"
            style={{ fontSize: 12, fontWeight: 600, padding: "7px 14px", cursor: "pointer", color: "#fff", background: "rgba(255,255,255,0.14)", display: "inline-flex", alignItems: "center", gap: "6px", whiteSpace: "nowrap" }}
            aria-label={`Rate ${movie.title}`}
            onClick={(e) => react(e, "like", (a) => onQuickAction(movie, a))}
          >
            <span>😀</span> Rate
          </button>
        </div>

        <button
          type="button"
          className="glass-pill"
          style={{ fontSize: 12, fontWeight: 600, padding: "7px 14px", cursor: "pointer", color: "#fff", background: "rgba(255,255,255,0.14)", display: "inline-flex", alignItems: "center", gap: "6px", whiteSpace: "nowrap" }}
          onClick={(e) => react(e, "watchlist", (a) => onQuickAction(movie, a))}
        >
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
          </svg>
          Watchlist
        </button>
      </div>
    </div>
  );
});

/* ─── The row ─────────────────────────────────────────────────────── */

/** Stand-in boxes drawn for a rail that has not come near the viewport:
 *  enough to fill the widest screen's first page. */
const RAIL_PLACEHOLDERS = 10;

function decodeRailImage(event: SyntheticEvent<HTMLDivElement>) {
  const image = event.target;
  if (image instanceof HTMLImageElement) {
    // Eager loading fetches bytes, but clipped images may still be decoded on
    // their first paint. Request that work as soon as each image finishes.
    void image.decode().catch(() => { /* Failed/replaced sources keep their normal fallback. */ });
  }
}

function ShelfRowInner({ shelf, index, priority, onOpenMovie, onOpenShelf, onQuickAction, onLoadMore, hasMore, loadingMore }: ShelfRowProps) {
  const trackRef = useRef<HTMLDivElement>(null);
  const sectionRef = useRef<HTMLElement>(null);
  const [edges, setEdges] = useState({ start: false, end: false });
  const reduceMotion = useReducedMotion();

  // Warm the entire row before it arrives vertically. A sliding horizontal
  // window still starts requests, decodes and React updates during the swipe.
  // Newly appended pages inherit the same eager loading immediately.
  const railNear = useInViewOnce(sectionRef, "900px");
  const preloadRail = !!priority || railNear;
  const wideCards = shelf.variant === "ranked" || shelf.variant === "wide";

  useEffect(() => {
    const t = trackRef.current;
    if (!t || !hasMore || !onLoadMore || loadingMore) return;
    const onScroll = () => {
      if (t.scrollWidth - t.scrollLeft - t.clientWidth <= 1.25 * t.clientWidth) {
        void onLoadMore().catch(() => { /* The tail button allows a retry. */ });
      }
    };
    t.addEventListener("scroll", onScroll, { passive: true });
    return () => t.removeEventListener("scroll", onScroll);
  }, [hasMore, loadingMore, onLoadMore]);

  const updateEdges = useCallback(() => {
    const t = trackRef.current;
    if (!t) return;
    const canLeft = t.scrollLeft > 6;
    const canRight = t.scrollLeft < t.scrollWidth - t.clientWidth - 6;
    setEdges((prev) => {
      if (prev.start === canLeft && prev.end === canRight) return prev;
      return { start: canLeft, end: canRight };
    });
  }, []);

  useEffect(() => {
    const t = trackRef.current;
    if (!t) return;
    t.addEventListener("scroll", updateEdges, { passive: true });
    const ro = new ResizeObserver(updateEdges);
    ro.observe(t);
    updateEdges();
    return () => {
      t.removeEventListener("scroll", updateEdges);
      ro.disconnect();
    };
  }, [updateEdges, shelf.movies.length, preloadRail]);

  // A hidden "See all" anchor lives here so SectionHeader's pill can trigger
  // the overlay without threading another callback through the DOM order.
  const openShelf = useCallback(() => onOpenShelf(shelf), [onOpenShelf, shelf]);
  const openMovie = useCallback((m: Recommendation) => onOpenMovie(m, shelf), [onOpenMovie, shelf]);
  const quickAction = useCallback(
    (m: Recommendation, a: QuickAction) => onQuickAction(m, a, shelf),
    [onQuickAction, shelf]
  );

  // ── Arrow paging ──
  // A page move sets the scroll position to the target at once, then slides
  // the cards that are on screen during the move from where they were to
  // their place with the house spring, as a transform. That runs on the
  // compositor, so it stays smooth while the main thread is busy (a rail
  // arriving with its artwork, hidden trailer players, a slower machine):
  // the old loop that set scrollLeft every frame stuttered whenever it was.
  // Another click mid-move continues from where the cards are; any wheel,
  // touch or click in the rail settles them where they are and hands
  // control back to the user.
  const glideRef = useRef<{ target: number; cards: HTMLElement[]; anims: Animation[] } | null>(null);
  /** Where the cards appear right now, in scroll coordinates. */
  const shownLeft = (t: HTMLElement, g: { cards: HTMLElement[] }) => {
    const card = g.cards[0];
    const shift = card ? new DOMMatrixReadOnly(getComputedStyle(card).transform).m41 : 0;
    return t.scrollLeft - shift;
  };
  const stopGlide = useCallback(() => {
    const g = glideRef.current;
    const t = trackRef.current;
    if (!g) return;
    glideRef.current = null;
    const left = t ? shownLeft(t, g) : null;
    g.anims.forEach((a) => a.cancel());
    if (t && left !== null) t.scrollLeft = left;
  }, []);
  useEffect(() => {
    const t = trackRef.current;
    if (!t) return;
    t.addEventListener("wheel", stopGlide, { passive: true });
    t.addEventListener("touchstart", stopGlide, { passive: true });
    t.addEventListener("pointerdown", stopGlide);
    return () => {
      t.removeEventListener("wheel", stopGlide);
      t.removeEventListener("touchstart", stopGlide);
      t.removeEventListener("pointerdown", stopGlide);
      stopGlide();
    };
  }, [stopGlide]);

  const scrollByPage = (dir: 1 | -1) => {
    const t = trackRef.current;
    if (!t) return;

    const distance = Math.max(240, Math.floor(t.clientWidth * 0.85));
    const max = Math.max(0, t.scrollWidth - t.clientWidth);
    const prev = glideRef.current;
    const from = prev ? shownLeft(t, prev) : t.scrollLeft;
    const target = Math.min(max, Math.max(0, (prev ? prev.target : t.scrollLeft) + dir * distance));
    glideRef.current = null;
    prev?.anims.forEach((a) => a.cancel());
    t.scrollLeft = target;
    if (reduceMotion || Math.abs(target - from) < 1) return;

    // Only the cards that are on screen at some point during the move.
    const lo = Math.min(from, target);
    const hi = Math.max(from, target) + t.clientWidth;
    const origin = t.getBoundingClientRect().left - t.scrollLeft;
    const cards = [...t.children].filter((el): el is HTMLElement => {
      if (!(el instanceof HTMLElement)) return false;
      const r = el.getBoundingClientRect();
      return r.right - origin > lo && r.left - origin < hi;
    });
    if (cards.length === 0) return;
    const shift = target - from;
    const timing = springTiming("smooth");
    const anims = cards.map((el) => el.animate([{ transform: `translateX(${shift}px)` }, { transform: "none" }], timing));
    const g = { target, cards, anims };
    glideRef.current = g;
    anims[0].finished.then(
      () => { if (glideRef.current === g) glideRef.current = null; },
      () => { /* cancelled: a new move or the user took over */ }
    );
  };

  return (
    <motion.section
      ref={sectionRef}
      className={`shelf-section${shelf.variant === "wide" ? " shelf-section--wide" : shelf.variant === "feature" ? " shelf-section--feature" : ""}`}
      id={`shelf-${shelf.id}`}
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -40px 0px" }}
      transition={{ ...spring.smooth, delay: Math.min(index, 2) * 0.05, opacity: { duration: 0.35, delay: Math.min(index, 2) * 0.05, ease: "easeOut" } }}
    >
      <SectionHeader shelf={shelf} onSeeAll={openShelf} />

      <div className="shelf-rail">
        <div ref={trackRef} className="shelf-track hide-scrollbar" role="list" aria-label={railName(shelf)} onLoadCapture={decodeRailImage}>
          {!preloadRail
            // Far below the fold: boxes of the cards' size hold the rail's
            // height. The real cards (about 38 elements each, 20-24 a rail)
            // mount when the rail comes within 900px, at the moment its
            // artwork starts loading. Mounting all fifteen rails up front
            // put ~11,000 elements in the page before the first scroll.
            ? Array.from({ length: Math.min(shelf.movies.length, RAIL_PLACEHOLDERS) }, (_, i) => (
              <div role="listitem" key={i} className="shelf-cell" aria-hidden>
                <div className={`shelf-card-wrap${wideCards ? " shelf-card-wrap--landscape" : ""}`}>
                  <div className={`shelf-poster-box${wideCards ? " shelf-poster-box--landscape" : ""}`} />
                  <div className="shelf-caption-space" />
                </div>
              </div>
            ))
            : shelf.variant === "spotlight"
            ? shelf.movies.map((m, i) => (
              <div role="listitem" key={recommendationId(m)} className="shelf-cell spotlight-cell">
                <SpotlightCard
                  movie={m}
                  priority={priority && i < 2}
                  prefetch={preloadRail}
                  onOpen={openMovie}
                  onQuickAction={quickAction}
                />
              </div>
            ))
            : shelf.movies.map((m, i) => (
              <div role="listitem" key={recommendationId(m)} className="shelf-cell">
                <PosterCard
                  movie={m}
                  rank={shelf.variant === "ranked" ? i + 1 : undefined}
                  landscape={wideCards}
                  priority={priority && i < 4}
                  prefetch={preloadRail}
                  onOpen={openMovie}
                  onQuickAction={quickAction}
                />
              </div>
            ))}
          {preloadRail && onLoadMore && hasMore && (
            <div role="listitem" className="shelf-cell shelf-load-more-cell">
              <button
                type="button"
                className="shelf-load-more"
                disabled={loadingMore}
                onClick={() => { void onLoadMore().catch(() => { /* Keep the button available to retry. */ }); }}
              >
                {loadingMore ? "Loading winners…" : "Load more winners"}
              </button>
            </div>
          )}
        </div>

        {edges.start && <div className="carousel-scrim left" />}
        {edges.end && <div className="carousel-scrim right" />}

        {edges.start && (
          <button
            type="button"
            className="carousel-btn carousel-btn-left"
            aria-label={`Scroll ${railName(shelf)} back`}
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation();
              e.preventDefault();
              scrollByPage(-1);
            }}
          >
            <svg style={{ pointerEvents: "none" }} width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><polyline points="15 18 9 12 15 6" /></svg>
          </button>
        )}
        {edges.end && (
          <button
            type="button"
            className="carousel-btn carousel-btn-right"
            aria-label={`Scroll ${railName(shelf)} forward`}
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation();
              e.preventDefault();
              scrollByPage(1);
            }}
          >
            <svg style={{ pointerEvents: "none" }} width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><polyline points="9 18 15 12 9 6" /></svg>
          </button>
        )}
      </div>
    </motion.section>
  );
}

export const ShelfRow = memo(ShelfRowInner);

/* ─── Grid item for the See-all overlay ───────────────────────────── */

export function ShelfCardGridItem({
  movie,
  onClick,
  onQuickAction,
}: {
  movie: Recommendation;
  onClick: () => void;
  onQuickAction?: (movie: Recommendation, action: QuickAction) => void;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.96 }}
      transition={{ ...spring.snappy, opacity: { duration: 0.18, ease: "easeOut" } }}
    >
      <PosterCard movie={movie} onOpen={onClick} onQuickAction={onQuickAction} />
    </motion.div>
  );
}
