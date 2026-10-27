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
import { emojiBurst } from "@/lib/emojiBurst";
import type { Shelf } from "./shelves";
import { AwardPill, PosterScore, Score } from "@/design-system/components/Score";
import { useAward } from "@/lib/awards";
import { useImdbRating } from "@/lib/imdbRatings";

export type QuickAction = "dislike" | "like" | "love" | "watchlist";

const NOW_MS = new Date().getTime();

/** "142" → "2h 22m"; empty string hides the segment when runtime unknown. */
function formatRuntime(minutes?: number | string | null): string {
  if (!minutes) return "";
  const num = typeof minutes === "number" ? minutes : parseFloat(String(minutes).replace(/[^\d.]/g, ""));
  if (!Number.isFinite(num) || num <= 0) return "";
  const h = Math.floor(num / 60);
  const m = Math.round(num % 60);
  return h > 0 ? `${h}h${m > 0 ? ` ${m}m` : ""}` : `${m}m`;
}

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
          <span>{shelf.title}</span>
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
          aria-label={`See all ${shelf.title}`}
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

  const handlePortalQuick = (action: QuickAction) => {
    handleMouseLeave();
    onQuickAction?.(movie, action);
  };

  const genres = movie.genres?.length ? movie.genres.slice(0, 3) : movie.primary_genre ? [movie.primary_genre] : [];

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
          aria-label={`${movie.title}${yearLabel(movie) ? ` (${yearLabel(movie)})` : ""} — open details`}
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

          {/* Standard Quick Actions on Poster */}
          {onQuickAction && (
            <div className="shelf-card-actions" onMouseEnter={handleActionsMouseEnter}>
              <div className="shelf-reaction-group">
                <div className="shelf-reaction-tray" role="group" aria-label="Reaction options">
                  <button
                    type="button"
                    className="shelf-reaction-item"
                    aria-label={`Dislike ${movie.title}`}
                    onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "dislike"); e.currentTarget.blur(); handleQuick("dislike"); }}
                  >
                    <span aria-hidden>🙁</span>
                    <span className="shelf-tooltip">Not for me</span>
                  </button>
                  <button
                    type="button"
                    className="shelf-reaction-item"
                    aria-label={`Like ${movie.title}`}
                    onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "like"); e.currentTarget.blur(); handleQuick("like"); }}
                  >
                    <span aria-hidden>😀</span>
                    <span className="shelf-tooltip">I like this</span>
                  </button>
                  <button
                    type="button"
                    className="shelf-reaction-item"
                    aria-label={`Love ${movie.title}`}
                    onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "love"); e.currentTarget.blur(); handleQuick("love"); }}
                  >
                    <span aria-hidden>😍</span>
                    <span className="shelf-tooltip">Love this!</span>
                  </button>
                </div>

                <button
                  type="button"
                  className="shelf-action-btn shelf-action-btn--reaction"
                  aria-label={`Rate ${movie.title}`}
                  onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "like"); e.currentTarget.blur(); handleQuick("like"); }}
                >
                  <span aria-hidden style={{ fontSize: 16 }}>😀</span>
                  <span className="shelf-tooltip">Rate</span>
                </button>
              </div>

              <button
                type="button"
                className="shelf-action-btn shelf-action-btn--watchlist"
                aria-label={`Add ${movie.title} to watchlist`}
                onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "watchlist"); e.currentTarget.blur(); handleQuick("watchlist"); }}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                  <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
                </svg>
                <span className="shelf-tooltip">Add to Watchlist</span>
              </button>
            </div>
          )}
        </div>

        <div className="shelf-card-info">
          <p className="poster-info-title">{movie.title}</p>
          <p className="poster-info-meta-text">
            {/* IMDb in the caption at every width (artwork keeps only the
                award pill); phones drop language/runtime so it fits. */}
            {imdb && (
              <span className="shelf-meta-rating">
                <Score source="imdb" value={imdb} size="sm" />
                {yearLabel(movie) && <span aria-hidden="true"> · </span>}
              </span>
            )}
            {[
              { key: "year", text: yearLabel(movie), className: undefined },
              { key: "lang", text: movie.original_language ? languageLabel(movie.original_language) : "", className: "shelf-meta-extra" },
              { key: "runtime", text: formatRuntime(movie.runtime), className: "shelf-meta-extra" },
            ]
              .filter((p) => p.text)
              .map((p, i) => (
                <span key={p.key} className={p.className}>
                  {i > 0 && <span aria-hidden="true"> · </span>}
                  {p.text}
                </span>
              ))}
          </p>
          {movie.cardReason && <p className="poster-info-reason">{movie.cardReason}</p>}
        </div>
      </div>

      {/* ── EXPANDED PREVIEW PORTAL (Hover delay popup, viewport-clamped & smooth) ── */}
      {mounted && isHovered && coords && createPortal(
        <AnimatePresence>
          <motion.div
            initial={{ opacity: 0, scale: 0.92, y: 16, filter: "blur(8px)" }}
            animate={{ opacity: 1, scale: 1, y: 0, filter: "blur(0px)" }}
            exit={{ opacity: 0, scale: 0.94, y: 8, transition: { duration: 0.22 } }}
            transition={{ ...spring.smooth, opacity: { duration: 0.3, ease: "easeOut" }, filter: { duration: 0.4, ease: [0.16, 1, 0.3, 1] } }}
            onMouseEnter={() => {
              if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current);
              setIsHovered(true);
            }}
            onMouseLeave={handleMouseLeave}
            style={{
              position: "fixed",
              top: coords.top,
              left: coords.left,
              width: coords.width,
              zIndex: 99999,
              borderRadius: "16px",
              // Fully opaque: at 0.98 the titles of the rail below showed
              // through the bottom of the card.
              background: "rgb(18, 19, 26)",
              border: "1px solid rgba(255, 255, 255, 0.14)",
              boxShadow: "0 24px 60px rgba(0, 0, 0, 0.9), 0 4px 20px rgba(0, 0, 0, 0.6)",
              overflow: "hidden",
              pointerEvents: "auto",
              transformOrigin: "center center",
              willChange: "transform, opacity",
            }}
          >
            {/* Landscape Header (16:9) */}
            <div
              style={{
                position: "relative",
                width: "100%",
                height: "170px",
                overflow: "hidden",
                cursor: "pointer",
                background: "#0c0d12",
              }}
              onClick={() => {
                handleMouseLeave();
                onOpen(movie);
              }}
            >
              <img
                src={previewImage}
                alt={movie.title}
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  objectPosition: "center 25%",
                }}
              />
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  background:
                    "linear-gradient(to top, rgba(18, 19, 26, 1) 0%, rgba(18, 19, 26, 0.45) 45%, transparent 100%)",
                }}
              />

              {imdb && <PosterScore value={imdb} className="ds-poster-score--hover" />}
              {/* Optional rank badge */}
              {rank != null && (
                <span
                  style={{
                    position: "absolute",
                    top: "10px",
                    left: "10px",
                    // Monochrome: the rank is information, not a brand colour.
                    background: "rgba(255, 255, 255, 0.92)",
                    borderRadius: "4px",
                    padding: "3px 7px",
                    fontSize: "11px",
                    fontWeight: 800,
                    color: "#0a0a0c",
                    letterSpacing: "0.02em",
                    fontVariantNumeric: "tabular-nums",
                    boxShadow: "0 2px 8px rgba(0,0,0,0.5)",
                  }}
                >
                  #{rank}
                </span>
              )}
            </div>

            {/* Content Body */}
            <div
              style={{
                padding: "0 18px 16px",
                marginTop: "-12px",
                position: "relative",
                display: "flex",
                flexDirection: "column",
                gap: "8px",
              }}
            >
              {award && (
                <div>
                  <AwardPill award={award.award} year={award.year} placement="inline" size="md" />
                </div>
              )}
              <h4
                style={{
                  margin: 0,
                  fontSize: "16px",
                  fontWeight: 700,
                  color: "#ffffff",
                  lineHeight: 1.25,
                  letterSpacing: "-0.01em",
                  cursor: "pointer",
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
                onClick={() => {
                  handleMouseLeave();
                  onOpen(movie);
                }}
              >
                {movie.title}
              </h4>

              {/* Chips row */}
              <div style={{ display: "flex", flexWrap: "wrap", gap: "5px", alignItems: "center" }}>
                {(movie.status === "Upcoming" || (movie.release_date && new Date(movie.release_date).getTime() > NOW_MS)) ? (
                  <span
                    style={{
                      fontSize: "11px",
                      fontWeight: 700,
                      padding: "2px 7px",
                      borderRadius: "6px",
                      background: "rgba(99, 102, 241, 0.25)",
                      border: "1px solid rgba(99, 102, 241, 0.45)",
                      color: "#a5b4fc",
                    }}
                  >
                    Upcoming
                  </span>
                ) : yearLabel(movie) ? (
                  <span
                    style={{
                      fontSize: "11.5px",
                      fontWeight: 600,
                      padding: "2px 7px",
                      borderRadius: "6px",
                      background: "rgba(255, 255, 255, 0.08)",
                      color: "rgba(255, 255, 255, 0.88)",
                    }}
                  >
                    {yearLabel(movie)}
                  </span>
                ) : null}

                {movie.certification && (
                  <span
                    style={{
                      fontSize: "11px",
                      fontWeight: 700,
                      padding: "1px 6px",
                      borderRadius: "4px",
                      border: "1px solid rgba(255, 255, 255, 0.25)",
                      color: "rgba(255, 255, 255, 0.85)",
                    }}
                  >
                    {movie.certification}
                  </span>
                )}

                {movie.original_language && (
                  <span
                    style={{
                      fontSize: "11.5px",
                      fontWeight: 600,
                      padding: "2px 7px",
                      borderRadius: "6px",
                      background: "rgba(255, 255, 255, 0.08)",
                      color: "rgba(255, 255, 255, 0.88)",
                    }}
                  >
                    {languageLabel(movie.original_language)}
                  </span>
                )}
                {formatRuntime(movie.runtime) && (
                  <span
                    style={{
                      fontSize: "11.5px",
                      fontWeight: 500,
                      padding: "2px 7px",
                      borderRadius: "6px",
                      background: "rgba(255, 255, 255, 0.08)",
                      color: "rgba(255, 255, 255, 0.7)",
                    }}
                  >
                    {formatRuntime(movie.runtime)}
                  </span>
                )}
                {genres.slice(0, 2).map((g) => (
                  <span
                    key={g}
                    style={{
                      fontSize: "11.5px",
                      fontWeight: 500,
                      padding: "2px 7px",
                      borderRadius: "6px",
                      background: "rgba(255, 255, 255, 0.08)",
                      color: "rgba(255, 255, 255, 0.7)",
                    }}
                  >
                    {g}
                  </span>
                ))}
              </div>

              {/* Synopsis excerpt */}
              {movie.overview && (
                <p
                  style={{
                    margin: 0,
                    fontSize: "12px",
                    lineHeight: 1.45,
                    color: "rgba(255, 255, 255, 0.68)",
                    display: "-webkit-box",
                    WebkitLineClamp: 2,
                    WebkitBoxOrient: "vertical",
                    overflow: "hidden",
                  }}
                >
                  {movie.overview}
                </p>
              )}

              {/* Action Buttons: View, Rate emoji, Watchlist */}
              <div style={{ display: "flex", alignItems: "center", gap: "8px", marginTop: "4px" }}>
                <button
                  type="button"
                  onClick={() => {
                    handleMouseLeave();
                    onOpen(movie);
                  }}
                  style={{
                    flex: 1,
                    height: "38px",
                    padding: "0 16px",
                    fontSize: "13px",
                    fontWeight: 700,
                    borderRadius: "999px",
                    background: "#ffffff",
                    color: "#000000",
                    border: "none",
                    display: "inline-flex",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: "6px",
                    cursor: "pointer",
                    transition: "transform 140ms ease, background-color 140ms ease",
                  }}
                  onMouseEnter={(e) => { e.currentTarget.style.background = "#f0f0f5"; e.currentTarget.style.transform = "scale(1.02)"; }}
                  onMouseLeave={(e) => { e.currentTarget.style.background = "#ffffff"; e.currentTarget.style.transform = "none"; }}
                >
                  <svg width="11" height="11" viewBox="0 0 24 24" fill="#000000">
                    <polygon points="5 3 19 12 5 21 5 3" />
                  </svg>
                  <span>View Details</span>
                </button>

                {onQuickAction && (
                  <>
                    <div className="shelf-reaction-group" style={{ position: "relative" }}>
                      <div className="shelf-reaction-tray" role="group" aria-label="Reaction options" style={{ bottom: "44px" }}>
                        <button
                          type="button"
                          className="shelf-reaction-item"
                          aria-label={`Dislike ${movie.title}`}
                          onClick={(e) => { emojiBurst(e.currentTarget, "dislike"); handlePortalQuick("dislike"); }}
                        >
                          <span aria-hidden>🙁</span>
                          <span className="shelf-tooltip">Not for me</span>
                        </button>
                        <button
                          type="button"
                          className="shelf-reaction-item"
                          aria-label={`Like ${movie.title}`}
                          onClick={(e) => { emojiBurst(e.currentTarget, "like"); handlePortalQuick("like"); }}
                        >
                          <span aria-hidden>😀</span>
                          <span className="shelf-tooltip">I like this</span>
                        </button>
                        <button
                          type="button"
                          className="shelf-reaction-item"
                          aria-label={`Love ${movie.title}`}
                          onClick={(e) => { emojiBurst(e.currentTarget, "love"); handlePortalQuick("love"); }}
                        >
                          <span aria-hidden>😍</span>
                          <span className="shelf-tooltip">Love this!</span>
                        </button>
                      </div>

                      <button
                        type="button"
                        style={{
                          width: "38px",
                          height: "38px",
                          borderRadius: "50%",
                          background: "rgba(255, 255, 255, 0.10)",
                          border: "1px solid rgba(255, 255, 255, 0.12)",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          cursor: "pointer",
                          transition: "background-color 140ms ease, transform 140ms ease",
                        }}
                        onMouseEnter={(e) => { e.currentTarget.style.background = "rgba(255, 255, 255, 0.20)"; e.currentTarget.style.transform = "scale(1.05)"; }}
                        onMouseLeave={(e) => { e.currentTarget.style.background = "rgba(255, 255, 255, 0.10)"; e.currentTarget.style.transform = "none"; }}
                        aria-label={`Rate ${movie.title}`}
                        onClick={(e) => { emojiBurst(e.currentTarget, "like"); handlePortalQuick("like"); }}
                      >
                        <span aria-hidden style={{ fontSize: 16 }}>😀</span>
                      </button>
                    </div>

                    <button
                      type="button"
                      style={{
                        width: "38px",
                        height: "38px",
                        borderRadius: "50%",
                        background: "rgba(255, 255, 255, 0.10)",
                        border: "1px solid rgba(255, 255, 255, 0.12)",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        color: "#ffffff",
                        cursor: "pointer",
                        transition: "background-color 140ms ease, transform 140ms ease",
                      }}
                      onMouseEnter={(e) => { e.currentTarget.style.background = "rgba(255, 255, 255, 0.20)"; e.currentTarget.style.transform = "scale(1.05)"; }}
                      onMouseLeave={(e) => { e.currentTarget.style.background = "rgba(255, 255, 255, 0.10)"; e.currentTarget.style.transform = "none"; }}
                      aria-label={`Add ${movie.title} to watchlist`}
                      onClick={(e) => { emojiBurst(e.currentTarget, "watchlist"); handlePortalQuick("watchlist"); }}
                    >
                      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                        <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
                      </svg>
                    </button>
                  </>
                )}
              </div>
            </div>
          </motion.div>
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
          <div className="shelf-reaction-tray" role="group" aria-label="Reaction options">
            <button
              type="button"
              className="shelf-reaction-item"
              aria-label={`Dislike ${movie.title}`}
              onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "dislike"); onQuickAction(movie, "dislike"); }}
            >
              <span aria-hidden>🙁</span>
              <span className="shelf-tooltip">Not for me</span>
            </button>
            <button
              type="button"
              className="shelf-reaction-item"
              aria-label={`Like ${movie.title}`}
              onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "like"); onQuickAction(movie, "like"); }}
            >
              <span aria-hidden>😀</span>
              <span className="shelf-tooltip">I like this</span>
            </button>
            <button
              type="button"
              className="shelf-reaction-item"
              aria-label={`Love ${movie.title}`}
              onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "love"); onQuickAction(movie, "love"); }}
            >
              <span aria-hidden>😍</span>
              <span className="shelf-tooltip">Love this!</span>
            </button>
          </div>

          <button
            type="button"
            className="glass-pill"
            style={{ fontSize: 12, fontWeight: 600, padding: "7px 14px", cursor: "pointer", color: "#fff", background: "rgba(255,255,255,0.14)", display: "inline-flex", alignItems: "center", gap: "6px", whiteSpace: "nowrap" }}
            aria-label={`Rate ${movie.title}`}
            onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "like"); onQuickAction(movie, "like"); }}
          >
            <span>😀</span> Rate
          </button>
        </div>

        <button
          type="button"
          className="glass-pill"
          style={{ fontSize: 12, fontWeight: 600, padding: "7px 14px", cursor: "pointer", color: "#fff", background: "rgba(255,255,255,0.14)", display: "inline-flex", alignItems: "center", gap: "6px", whiteSpace: "nowrap" }}
          onClick={(e) => { e.stopPropagation(); emojiBurst(e.currentTarget, "watchlist"); onQuickAction(movie, "watchlist"); }}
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
  }, [updateEdges, shelf.movies.length]);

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
      className="shelf-section"
      id={`shelf-${shelf.id}`}
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -40px 0px" }}
      transition={{ ...spring.smooth, delay: Math.min(index, 2) * 0.05, opacity: { duration: 0.35, delay: Math.min(index, 2) * 0.05, ease: "easeOut" } }}
    >
      <SectionHeader shelf={shelf} onSeeAll={openShelf} />

      <div className="shelf-rail">
        <div ref={trackRef} className="shelf-track hide-scrollbar" role="list" aria-label={shelf.title} onLoadCapture={decodeRailImage}>
          {shelf.variant === "spotlight"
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
                  landscape={shelf.variant === "ranked"}
                  priority={priority && i < 4}
                  prefetch={preloadRail}
                  onOpen={openMovie}
                  onQuickAction={quickAction}
                />
              </div>
            ))}
          {onLoadMore && hasMore && (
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
            aria-label={`Scroll ${shelf.title} back`}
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
            aria-label={`Scroll ${shelf.title} forward`}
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
