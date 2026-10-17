"use client";

import { AwardPill, Score } from "@/design-system/components/Score";
import { useAward } from "@/lib/awards";
import { useImdbRating } from "@/lib/imdbRatings";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { preconnect } from "react-dom";

import { motion, AnimatePresence, useReducedMotion } from "framer-motion";

import { fetchTrailerKey, posterUrl, languageLabel, recommendationId, type Recommendation } from "@/lib/api";
import { useBackdrop, usePoster, useTitleLogo } from "@/lib/usePoster";
import HeroTrailer from "@/components/dashboard/HeroTrailer";
import { emojiBurst } from "@/lib/emojiBurst";
import { heroPalette, paletteSourceFor, type HeroPalette } from "@/lib/heroPalette";
import { useHeroTrailersHeld, useHeroTrailersPaused } from "@/lib/heroTrailerHold";
import { setTrailerConsent, useTrailerConsent } from "@/lib/privacy";
import { isLowEndDevice } from "@/lib/deviceClass";

const ROTATE_MS = 8000;
const MAX_ITEMS = 5;
/** Hover dwell before a trailer glimpse starts — long enough that sweeping
 *  the pointer across the page never triggers video. */
const PREVIEW_HOVER_MS = 900;

/** Touch devices auto-play the glimpse (there is no hover to ask for it). */
const AUTO_PREVIEW_DELAY_MS = 2500;
/** An auto-started glimpse yields to the next slide after this long. */
const AUTO_PREVIEW_MAX_MS = 30_000;

type NetInfo = { saveData?: boolean; effectiveType?: string };
function netInfo(): NetInfo | undefined {
  if (typeof navigator === "undefined") return undefined;
  return (navigator as Navigator & { connection?: NetInfo }).connection;
}

/** Data Saver or 2G: no video at all, not even on request. */
function prefersSaveData(): boolean {
  const conn = netInfo();
  return !!conn?.saveData || /(^|-)2g$/.test(conn?.effectiveType ?? "");
}

/** Responsive TMDB backdrop: w780 for phones, w1280 for tablets, up to
 *  original 4K (3840w) for desktop/retina. `lite` (low-end devices) stops at
 *  w1280: a decoded 4K still is ~33 MB of memory per image, w1280 ~3.7 MB. */
function backdropSrcSet(src: string | null, lite = false): string | undefined {
  if (!src) return undefined;
  let w780: string, w1280: string, original: string;
  if (src.includes("/t/p/original/")) {
    w780 = src.replace("/t/p/original/", "/t/p/w780/");
    w1280 = src.replace("/t/p/original/", "/t/p/w1280/");
    original = src;
  } else if (src.includes("/t/p/w1280/")) {
    w780 = src.replace("/t/p/w1280/", "/t/p/w780/");
    w1280 = src;
    original = src.replace("/t/p/w1280/", "/t/p/original/");
  } else {
    return undefined;
  }
  return lite ? `${w780} 780w, ${w1280} 1280w` : `${w780} 780w, ${w1280} 1280w, ${original} 3840w`;
}

/** Hero scrolled away (or tab hidden) this long: unload every trailer player.
 *  Each is a full YouTube page in its own process (~100-150 MB), and they
 *  used to stay loaded for the whole visit while people browsed the rails. */
const RELEASE_OFFSCREEN_MS = 20_000;
const RELEASE_HIDDEN_MS = 60_000;

function formatRuntime(minutes?: number | string | null): string {
  if (!minutes) return "";
  const num = typeof minutes === "number" ? minutes : parseFloat(String(minutes).replace(/[^\d.]/g, ""));
  if (!Number.isFinite(num) || num <= 0) return "";
  const h = Math.floor(num / 60);
  const m = Math.round(num % 60);
  if (h > 0) {
    return m > 0 ? `${h}h ${m}m` : `${h}h`;
  }
  return `${m}m`;
}

interface Props {
  movies: Recommendation[];
  seenIds?: Set<number>;
  onOpenDetail: (movie: Recommendation) => void;
  onWatchlist?: (movie: Recommendation) => void;
  onLike?: (movie: Recommendation) => void;
  onAction?: (movie: Recommendation, action: "dislike" | "like" | "love" | "watchlist") => void;
  /** Dominant colours of the showing slide's artwork (null = no clear tint). */
  onPalette?: (palette: HeroPalette | null) => void;
}

export default function HeroCarousel({ movies, seenIds, onOpenDetail, onWatchlist, onLike, onAction, onPalette }: Props) {
  const [dismissedIds, setDismissedIds] = useState<Set<number>>(new Set());

  const activeMovies = useMemo(
    () => {
      const uniqueIds = new Set<number>();
      return movies.filter((m) => {
        const id = Number(recommendationId(m));
        if (uniqueIds.has(id)) return false;
        if (dismissedIds.has(id)) return false;
        if (seenIds && seenIds.has(id)) return false;
        uniqueIds.add(id);
        return true;
      });
    },
    [movies, dismissedIds, seenIds]
  );
  const items = useMemo(() => activeMovies.slice(0, MAX_ITEMS), [activeMovies]);

  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(false);
  const reduceMotion = useReducedMotion();

  // Auto-rotation also stops while keyboard focus is inside the hero, while
  // it is scrolled off-screen, and while the tab is hidden (WCAG 2.2.2, and
  // no point decoding backdrops nobody can see).
  const [focusWithin, setFocusWithin] = useState(false);
  const [offscreen, setOffscreen] = useState(false);
  const [tabHidden, setTabHidden] = useState(false);
  const sectionRef = useRef<HTMLElement>(null);

  useEffect(() => {
    const el = sectionRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(([e]) => setOffscreen(!e.isIntersecting), { threshold: 0.15 });
    io.observe(el);
    return () => io.disconnect();
  }, [items.length > 0]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const onVis = () => setTabHidden(document.visibilityState === "hidden");
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, []);

  // ── Trailer glimpses ──
  // Hover the billboard (or press Preview on touch) and the still comes alive
  // with a muted trailer. Never under reduced motion or Data Saver.
  const [saveData] = useState(prefersSaveData);
  const canPreview = !reduceMotion && !saveData;
  const [hoverIntent, setHoverIntent] = useState(false);
  const [manualPreview, setManualPreview] = useState(false);
  const [trailerPlayingId, setTrailerPlayingId] = useState<number | null>(null);
  const [muted, setMuted] = useState(true);
  const hoverTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Phones/tablets have no hover: once a slide has settled, its glimpse
  // starts on its own (muted).
  const [isTouch, setIsTouch] = useState(false);
  useEffect(() => {
    const query = window.matchMedia("(hover: none)");
    const update = () => setIsTouch(query.matches);
    update();
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  const [autoIntent, setAutoIntent] = useState(false);
  // Hover/auto glimpses load YouTube without a click, so they wait for an
  // explicit opt-in (ePrivacy Art. 5(3)). Pressing Preview is itself an
  // explicit request and always works. (Connection "3g" used to block
  // autoplay too, but browsers report that estimate on plenty of fast
  // Wi-Fi, so previews silently never started for those people.)
  const trailerConsent = useTrailerConsent();
  const autoAllowed = trailerConsent === "granted";
  // With consent, the slides' players load and prime in the background
  // (see the trailer pool below) so hover/auto-start plays HD at once.
  // While a foreground trailer plays (detail modal), phones release the hero's
  // own players: three 1080p players at once starve the one being watched.
  const trailerHeld = useHeroTrailersHeld() && isTouch;
  // Anything covering the hero (detail modal, "See all") stops its preview.
  const covered = useHeroTrailersPaused();
  // Low-end devices warm only the showing player; other devices also warm
  // the next one. Keep background work bounded to at most two players.
  const [lowEnd] = useState(isLowEndDevice);
  // Away from the hero for a while: release the players (see RELEASE_*_MS).
  // Coming back clears it at once (the effect's cleanup) and they re-warm.
  const away = offscreen || tabHidden;
  const [released, setReleased] = useState(false);
  useEffect(() => {
    if (!away) return;
    const t = setTimeout(() => setReleased(true), tabHidden ? RELEASE_HIDDEN_MS : RELEASE_OFFSCREEN_MS);
    return () => {
      clearTimeout(t);
      setReleased(false);
    };
  }, [away, tabHidden]);
  const dormant = away && released;
  const warmTrailer = canPreview && autoAllowed && !trailerHeld && !dormant;
  const previewActive =
    canPreview && !trailerHeld && !covered && (manualPreview || (autoAllowed && (hoverIntent || autoIntent))) && !offscreen && !tabHidden;

  useEffect(() => () => {
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current);
  }, []);

  const handleHeroEnter = () => {
    if (isTouch) return;
    setPaused(true);
    if (!canPreview || !autoAllowed || !window.matchMedia("(hover: hover)").matches) return;
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current);
    hoverTimerRef.current = setTimeout(() => setHoverIntent(true), PREVIEW_HOVER_MS);
  };
  const handleHeroLeave = () => {
    if (isTouch) return;
    setPaused(false);
    if (hoverTimerRef.current) clearTimeout(hoverTimerRef.current);
    hoverTimerRef.current = null;
    setHoverIntent(false);
    setManualPreview(false);
  };

  // No trailer / blocked / ended: quietly fall back to the still.
  const handlePreviewUnavailable = useCallback(() => {
    setManualPreview(false);
    setHoverIntent(false);
    setAutoIntent(false);
  }, []);

  // Playback belongs to one title. A slide change must show its still on the
  // very first render, even while the previous trailer is winding down.
  const safeIndex = items.length > 0 ? Math.min(index, items.length - 1) : 0;
  const movie = items[safeIndex];
  const currentId = movie ? Number(recommendationId(movie)) : 0;
  const trailerPlaying = trailerPlayingId === currentId;
  const rotationPaused = paused || focusWithin || offscreen || tabHidden || covered || manualPreview || trailerPlaying;

  // The Preview / ▶ control does what it shows. A hover or auto-start that
  // is still loading isn't "on" from the user's point of view, so pressing
  // the button then must keep it going, not cancel it (it used to stop the
  // loading trailer, so previews seemed never to play).
  const previewOn = manualPreview || trailerPlaying;
  const previewLoading = previewActive && !trailerPlaying;
  const togglePreview = useCallback(() => {
    if (previewOn) {
      setManualPreview(false);
      setHoverIntent(false);
      setAutoIntent(false);
    } else {
      setManualPreview(true);
    }
  }, [previewOn]);

  // Trailer ids for all (≤5) slides up front: our own API, no YouTube
  // contact, so it needs no consent. Then each preview starts with the key
  // already known. Once trailers are allowed, open YouTube's connections early.
  useEffect(() => {
    if (!canPreview || items.length === 0) return;
    const ids = items.map((m) => Number(recommendationId(m))).filter(Boolean);
    ids.forEach((id) => void fetchTrailerKey(id));
  }, [canPreview, items]);
  useEffect(() => {
    if (!warmTrailer) return;
    preconnect("https://www.youtube-nocookie.com");
    preconnect("https://www.youtube.com");
    preconnect("https://i.ytimg.com");
  }, [warmTrailer]);

  // Touch auto-preview: arm after the slide settles; re-arms per slide.
  useEffect(() => {
    if (!isTouch || !canPreview || !autoAllowed || offscreen || tabHidden || items.length === 0) return;
    const t = setTimeout(() => setAutoIntent(true), AUTO_PREVIEW_DELAY_MS);
    return () => {
      clearTimeout(t);
      setAutoIntent(false);
    };
  }, [isTouch, canPreview, autoAllowed, offscreen, tabHidden, safeIndex, items.length]);

  // Cap an auto-started glimpse so one trailer never holds the billboard.
  useEffect(() => {
    if (!autoIntent || !trailerPlaying || items.length < 2) return;
    const t = setTimeout(() => {
      setAutoIntent(false);
      setIndex((i) => (i + 1) % items.length);
    }, AUTO_PREVIEW_MAX_MS);
    return () => clearTimeout(t);
  }, [autoIntent, trailerPlaying, items.length]);

  // Auto-rotate. Pauses on hover/touch, focus, off-screen or hidden tab.
  useEffect(() => {
    if (items.length < 2 || rotationPaused) return;
    const t = setInterval(() => {
      setIndex((i) => (i + 1) % items.length);
    }, ROTATE_MS);
    return () => clearInterval(t);
  }, [items.length, rotationPaused]);

  // Warm the next slide's backdrop so the cross-fade never lands on black.
  const nextMovie = items.length > 1 ? items[(safeIndex + 1) % items.length] : undefined;
  const nextBackdrop = useBackdrop(
    nextMovie?.backdrop_path,
    nextMovie ? recommendationId(nextMovie) : 0,
    "original",
    !!nextMovie && !away
  );
  useEffect(() => {
    if (!nextBackdrop.src || away) return;
    const img = new Image();
    const srcSet = backdropSrcSet(nextBackdrop.src, lowEnd);
    if (srcSet) {
      img.sizes = "100vw";
      img.srcset = srcSet;
    }
    img.src = nextBackdrop.src;
  }, [nextBackdrop.src, away, lowEnd]);

  // ── Trailer pool ──
  // Primed players for the showing slide and the next one only (each player
  // is a whole YouTube page: ~100-150 MB). Rotation moves forward, so the
  // next slide can buffer before navigation. Start both together: waiting
  // for the current player to finish priming stalled the next one whenever
  // the current preview became active before its hidden priming completed.
  const poolIds = useMemo(() => {
    if (!canPreview || items.length === 0 || dormant) return [] as number[];
    const ids = items.map((m) => Number(recommendationId(m)));
    if (!warmTrailer) return previewActive ? [ids[safeIndex]] : [];
    const order = ids.map((_, k) => ids[(safeIndex + k) % ids.length]);
    const out = order.slice(0, lowEnd ? 1 : 2);
    // Render in slide order, never "showing slide first": a keyed list
    // whose order changes makes React MOVE the iframes, and a moved iframe
    // reloads — a new, untracked player that kept playing (and, once the
    // user had unmuted, was heard) behind the slide actually showing.
    const slot = new Map(ids.map((id, k) => [id, k]));
    return out.sort((a, b) => (slot.get(a) ?? 0) - (slot.get(b) ?? 0));
  }, [canPreview, items, warmTrailer, previewActive, safeIndex, lowEnd, dormant]);
  const noop = useCallback(() => {}, []);

  const goTo = useCallback(
    (target: number | ((current: number) => number)) => {
      setManualPreview(false);
      setAutoIntent(false);
      if (items.length === 0) return;
      setIndex((previous) => {
        const targetIndex = typeof target === "function" ? target(Math.min(previous, items.length - 1)) : target;
        return ((targetIndex % items.length) + items.length) % items.length;
      });
    },
    [items.length]
  );

  const handleActionInternal = useCallback(
    (m: Recommendation, action: "dislike" | "like" | "love" | "watchlist") => {
      const id = Number(recommendationId(m));
      if (id) {
        setDismissedIds((prev) => new Set(prev).add(id));
      }
      if (onAction) {
        onAction(m, action);
      } else if (action === "watchlist" && onWatchlist) {
        onWatchlist(m);
      } else if (onLike) {
        onLike(m);
      }
    },
    [onAction, onWatchlist, onLike]
  );

  const handleWatchlistInternal = useCallback(
    (m: Recommendation) => {
      const id = Number(recommendationId(m));
      if (id) {
        setDismissedIds((prev) => new Set(prev).add(id));
      }
      if (onWatchlist) {
        onWatchlist(m);
      }
    },
    [onWatchlist]
  );

  const touchStartXRef = useRef<number | null>(null);
  const touchStartYRef = useRef<number | null>(null);
  const suppressTouchClickRef = useRef(false);

  const handleTouchStart = (e: React.TouchEvent) => {
    suppressTouchClickRef.current = false;
    if (e.touches.length !== 1) return;
    setPaused(true);
    touchStartXRef.current = e.touches[0].clientX;
    touchStartYRef.current = e.touches[0].clientY;
  };

  const handleTouchEnd = (e: React.TouchEvent) => {
    if (touchStartXRef.current === null || touchStartYRef.current === null) return;
    const deltaX = e.changedTouches[0].clientX - touchStartXRef.current;
    const deltaY = e.changedTouches[0].clientY - touchStartYRef.current;
    suppressTouchClickRef.current = Math.abs(deltaX) > 10 || Math.abs(deltaY) > 10;

    // Minimum swipe threshold (40px); horizontal swipe must beat vertical.
    if (Math.abs(deltaX) > 40 && Math.abs(deltaX) > Math.abs(deltaY)) {
      if (deltaX < 0) {
        goTo((i) => i + 1); // Swiped left -> next title
      } else {
        goTo((i) => i - 1); // Swiped right -> previous title
      }
    }
    clearTouch();
  };

  const clearTouch = () => {
    touchStartXRef.current = null;
    touchStartYRef.current = null;
    // Touch has no "mouse leave": resume rotation once the finger lifts
    // or the browser takes over a vertical scroll.
    setPaused(false);
  };

  if (items.length === 0) return null;

  const askConsent = canPreview && trailerConsent === null;
  const slide = movie && (
    <HeroSlide
      key={recommendationId(movie)}
      movie={movie}
      priority={safeIndex === 0}
      askTrailerConsent={askConsent}
      trailerPlaying={trailerPlaying}
      onPalette={onPalette}
      onOpenDetail={onOpenDetail}
      onWatchlist={handleWatchlistInternal}
      onLike={(m) => handleActionInternal(m, "like")}
      onAction={handleActionInternal}
      staticOnTouch={isTouch}
      liteImages={lowEnd}
    />
  );

  return (
    <>
    <section
      ref={sectionRef}
      className="hero-section"
      aria-label="Featured"
      aria-roledescription="carousel"
      onPointerDownCapture={() => { suppressTouchClickRef.current = false; }}
      onClickCapture={(e) => {
        if (suppressTouchClickRef.current && e.detail !== 0) {
          e.preventDefault();
          e.stopPropagation();
        }
      }}
      onClick={(e) => {
        // Controls keep their own actions; the artwork, copy and empty space
        // open the movie currently showing. A swipe must never open a sheet.
        if ((e.target as Element).closest("button, a, input, select, textarea, [role='button']")) return;
        onOpenDetail({ ...movie, reason: undefined });
      }}
      // Pause for keyboard focus only (WCAG 2.2.2). A mouse click on a dot
      // also focuses it, and that focus outlived the hover, so rotation
      // stayed paused after the pointer left.
      onFocus={(e) => setFocusWithin(e.target instanceof Element && e.target.matches(":focus-visible"))}
      onBlur={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setFocusWithin(false);
      }}
      style={{
        position: "relative",
        width: "100%",
        // Height lives in CSS (.hero-section): billboard on desktop,
        // 16:9 media + copy below it on phones.
        // The artwork bleeds down behind the first rail (.hero-art), so only
        // the sides are clipped; the rails (z-index 1) paint over it.
        overflowX: "clip",
        overflowY: "visible",
        zIndex: 0,
        touchAction: "pan-y",
        userSelect: "none",
        WebkitUserSelect: "none",
        cursor: "pointer",
      }}
      onMouseEnter={handleHeroEnter}
      onMouseLeave={handleHeroLeave}
      // ←/→ while focus is inside the hero (its arrows, dots, buttons).
      onKeyDown={(e) => {
        if (items.length < 2 || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
        if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
        e.preventDefault();
        const direction = e.key === "ArrowRight" ? 1 : -1;
        goTo((i) => i + direction);
      }}
      onTouchStart={handleTouchStart}
      onTouchEnd={handleTouchEnd}
      onTouchCancel={() => { suppressTouchClickRef.current = true; clearTouch(); }}
    >
      {/* Parallax is a CSS scroll-driven animation (.hero-parallax), run by
          the compositor in step with the scroll. The old rAF version lagged
          a frame behind and made the hero shudder while scrolling. */}
      <div className="hero-parallax">
        {/* Trailer pool, under the slides: a slide's still fades out while
            its footage plays (.hero-art.is-trailer), revealing it here. */}
        {poolIds.map((id) => (
          <HeroTrailer
            key={id}
            tmdbId={id}
            active={id === currentId && previewActive}
            warm={warmTrailer}
            muted={muted}
            onPlayingChange={id === currentId ? (playing) => {
              setTrailerPlayingId((previous) => playing ? id : previous === id ? null : previous);
            } : noop}
            onUnavailable={id === currentId ? handlePreviewUnavailable : undefined}
          />
        ))}
        {/* Touch screens replace the still in one frame. Cross-fading two
            masked, full-width backdrops causes visible compositor flashes on
            mobile GPUs, especially while a swipe also scrolls the page. */}
        {isTouch ? slide : <AnimatePresence mode="popLayout">{slide}</AnimatePresence>}
      </div>

      {/* Trailer control. Phones: always on the 16:9 media (no hover there);
          pressing it is an explicit request, so it works without autoplay
          consent. Desktop: a small glyph stacked above the sound toggle,
          shown only while a preview loads or plays, to stop it. */}
      {canPreview && movie && (
        <button
          type="button"
          className={`hero-media-play${previewLoading ? " is-loading" : ""}${!previewActive && !trailerPlaying ? " is-idle" : ""}`}
          onClick={togglePreview}
          aria-label={previewOn ? "Stop trailer preview" : `Play ${movie.title} trailer preview`}
          aria-pressed={previewOn}
          aria-busy={previewLoading}
        >
          {previewOn && !previewLoading ? (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
              <rect x="6" y="5" width="4" height="14" rx="1" />
              <rect x="14" y="5" width="4" height="14" rx="1" />
            </svg>
          ) : (
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
              <polygon points="7 4 20 12 7 20 7 4" />
            </svg>
          )}
        </button>
      )}

      {/* Sound toggle — only while a trailer glimpse is actually playing. */}
      {trailerPlaying && (
        <button
          type="button"
          className="hero-mute-btn"
          onClick={() => setMuted((m) => !m)}
          aria-label={muted ? "Unmute trailer" : "Mute trailer"}
          aria-pressed={!muted}
        >
          {muted ? (
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              <line x1="23" y1="9" x2="17" y2="15" />
              <line x1="17" y1="9" x2="23" y2="15" />
            </svg>
          ) : (
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
              <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
              <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
            </svg>
          )}
        </button>
      )}

      {/* Desktop prev/next. Touch screens swipe instead (CSS hides these
          on hover-less devices and phone widths). */}
      {items.length > 1 && (
        <>
          <button
            type="button"
            className="hero-arrow hero-arrow--prev"
            data-press="off"
            onClick={() => goTo((i) => i - 1)}
            aria-label="Previous featured title"
          >
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <polyline points="15 18 9 12 15 6" />
            </svg>
          </button>
          <button
            type="button"
            className="hero-arrow hero-arrow--next"
            data-press="off"
            onClick={() => goTo((i) => i + 1)}
            aria-label="Next featured title"
          >
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <polyline points="9 18 15 12 9 6" />
            </svg>
          </button>
        </>
      )}

      {/* Pagination dots */}
      {items.length > 1 && (
        <div className="hero-dots" role="group" aria-label="Featured titles">
          {items.map((_, i) => (
            <button
              key={i}
              type="button"
              onClick={() => goTo(i)}
              aria-label={`Show featured title ${i + 1} of ${items.length}`}
              aria-current={i === safeIndex ? "true" : undefined}
              style={{
                padding: "8px 4px",
                background: "transparent",
                border: "none",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
              }}
            >
              <span
                style={{
                  position: "relative",
                  display: "block",
                  width: i === safeIndex ? 26 : 8,
                  height: 4,
                  borderRadius: 999,
                  overflow: "hidden",
                  background: i === safeIndex ? "rgba(255,255,255,0.25)" : "rgba(255,255,255,0.30)",
                  transition: "width 240ms ease, background 240ms ease",
                }}
              >
                {i === safeIndex && !rotationPaused && !reduceMotion && (
                  <motion.span
                    key={`prog-${safeIndex}`}
                    initial={{ scaleX: 0 }}
                    animate={{ scaleX: 1 }}
                    transition={{ duration: ROTATE_MS / 1000, ease: "linear" }}
                    style={{
                      position: "absolute",
                      inset: 0,
                      transformOrigin: "left center",
                      borderRadius: 999,
                      background: "rgba(255,255,255,0.95)",
                    }}
                  />
                )}
                {i === safeIndex && (rotationPaused || reduceMotion) && (
                  <span style={{ position: "absolute", inset: 0, borderRadius: 999, background: "rgba(255,255,255,0.95)" }} />
                )}
              </span>
            </button>
          ))}
        </div>
      )}
    </section>
    {/* Phones/tablets: the hero has a fixed height there, so the prompt
        sits below it in normal flow (it used to overflow onto the rails). */}
    {askConsent && (
      <div className="hero-consent-row">
        <TrailerConsentPrompt className="hero-consent--below" />
      </div>
    )}
    </>
  );
}

function HeroSlide({
  movie,
  priority,
  askTrailerConsent,
  trailerPlaying,
  onPalette,
  onOpenDetail,
  onWatchlist,
  onLike,
  onAction,
  staticOnTouch,
  liteImages,
}: {
  movie: Recommendation;
  /** First slide is the LCP element: fetch it at high priority. */
  priority: boolean;
  /** Not yet asked whether trailers may autoplay: show the one-time prompt. */
  askTrailerConsent: boolean;
  trailerPlaying: boolean;
  onPalette?: (palette: HeroPalette | null) => void;
  onOpenDetail: (m: Recommendation) => void;
  onWatchlist?: (m: Recommendation) => void;
  onLike?: (m: Recommendation) => void;
  onAction?: (m: Recommendation, action: "dislike" | "like" | "love" | "watchlist") => void;
  staticOnTouch: boolean;
  /** Low-end device: no 4K backdrop rendition. */
  liteImages: boolean;
}) {
  const tmdbId = recommendationId(movie);
  const backdrop = useBackdrop(movie.backdrop_path, tmdbId, "original");
  const poster = usePoster(movie.poster_path, tmdbId, "original", movie.original_language);
  const liveLogo = useTitleLogo(tmdbId);

  const backdropUrl = backdrop.src || poster;
  const hasRealBackdrop = !!backdrop.src;

  // Ambient underglow: sample this slide's artwork once it is showing, in
  // idle time so it never competes with the hero image itself.
  useEffect(() => {
    if (!onPalette) return;
    const src = paletteSourceFor(backdropUrl);
    if (!src) return;
    let cancelled = false;
    const run = () => {
      heroPalette(src).then((p) => {
        if (!cancelled) onPalette(p);
      });
    };
    const ric = typeof window.requestIdleCallback === "function"
      ? window.requestIdleCallback(run, { timeout: 1200 })
      : window.setTimeout(run, 200);
    return () => {
      cancelled = true;
      if (typeof window.cancelIdleCallback === "function") window.cancelIdleCallback(ric);
      else window.clearTimeout(ric);
    };
  }, [backdropUrl, onPalette]);

  const year = movie.year ? String(movie.year) : "";
  const lang = movie.original_language ? languageLabel(movie.original_language) : "";
  const runtime = formatRuntime(movie.runtime);
  // IMDb only, with its mark (design-system Score); never a TMDB average.
  const score = useImdbRating(recommendationId(movie), movie.imdb_rating);
  const award = useAward(recommendationId(movie));
  const chips = [year, lang, runtime].filter(Boolean);

  return (
    <motion.div
      key={recommendationId(movie)}
      initial={staticOnTouch ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={staticOnTouch ? undefined : { opacity: 0 }}
      transition={{ duration: staticOnTouch ? 0 : 0.6, ease: "easeInOut" }}
      style={{ position: "absolute", inset: 0 }}
    >
      {/* Background layer with Ken Burns animation. It extends past the
          hero by --hero-bleed and fades out behind the first rail, so the
          artwork carries into the page instead of ending in a colour band. */}
      <motion.div
        className={`hero-art${trailerPlaying ? " is-trailer" : ""}`}
        initial={staticOnTouch ? false : { scale: 1.06 }}
        animate={{ scale: 1 }}
        transition={{ duration: staticOnTouch ? 0 : 7.5, ease: "easeOut" }}
      >
        <img
          src={backdropUrl}
          srcSet={hasRealBackdrop ? backdropSrcSet(backdrop.src, liteImages) : undefined}
          sizes="100vw"
          fetchPriority={priority ? "high" : undefined}
          decoding={priority ? "sync" : "async"}
          alt=""
          className={`hero-backdrop-img ${!hasRealBackdrop ? "hero-backdrop-blur" : ""}`}
          style={{
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
            objectFit: "cover",
            objectPosition: "center 22%",
            ...(!hasRealBackdrop && { filter: "blur(24px) saturate(1.4)", transform: "scale(1.1)" }),
          }}
        />
        <div aria-hidden className="hero-art-scrim" />
      </motion.div>


      {/* Foreground copy layer */}
      <div className="hero-copy-layer">
        <motion.div
          className={`hero-copy${trailerPlaying ? " is-quiet" : ""}`}
          initial={staticOnTouch ? false : { opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          exit={staticOnTouch ? undefined : { opacity: 0, y: -6 }}
          transition={{ duration: staticOnTouch ? 0 : 0.35, ease: "easeOut" }}
        >
          {movie.kicker && (
            <span className={`hero-kicker${movie.kicker === "Trending now" ? " is-trending" : ""}`}>
              {movie.kicker}
            </span>
          )}

          <div
            style={{
              minHeight: "54px",
              display: "flex",
              alignItems: "flex-end",
              margin: "4px 0 8px",
            }}
          >
            {liveLogo ? (
              <img
                src={posterUrl(liveLogo, "w500")}
                alt={movie.title}
                width={320}
                height={68}
                style={{
                  maxHeight: "clamp(50px, 8.5vw, 68px)",
                  maxWidth: "min(320px, 78vw)",
                  width: "auto",
                  height: "auto",
                  objectFit: "contain",
                  filter: "drop-shadow(0 4px 18px rgba(0,0,0,0.95)) drop-shadow(0 1px 4px rgba(0,0,0,0.8))",
                }}
              />
            ) : (
              <h2
                style={{
                  margin: 0,
                  fontSize: "clamp(24px, 5vw, 40px)",
                  fontWeight: 800,
                  letterSpacing: "-0.03em",
                  lineHeight: 1.1,
                  color: "#fff",
                  textShadow: "0 2px 14px rgba(0,0,0,0.85)",
                  maxWidth: 620,
                }}
              >
                {movie.title}
              </h2>
            )}
          </div>

          {(chips.length > 0 || score || award) && (
            <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8, marginTop: 10 }}>
              {award && <AwardPill award={award.award} year={award.year} placement="inline" size="md" />}
              {chips.map((c) => (
                <span key={c} className="hero-chip" aria-hidden>
                  {c}
                </span>
              ))}
              {score && (
                <span className="hero-chip hero-chip--score">
                  <Score source="imdb" value={score} size="md" />
                </span>
              )}
            </div>
          )}

          {movie.reason && <p className="hero-why">{movie.reason}</p>}

          {movie.overview && (
            <p
              className="desktop-only hero-overview"
              style={{
                margin: "12px 0 0",
                fontSize: 14,
                lineHeight: 1.55,
                color: "rgba(255,255,255,0.85)",
                maxWidth: 540,
                WebkitLineClamp: 3,
                WebkitBoxOrient: "vertical",
                overflow: "hidden",
                textShadow: "0 1px 8px rgba(0,0,0,0.7)",
              }}
            >
              {movie.overview}
            </p>
          )}

          <div style={{ display: "flex", alignItems: "center", gap: "8px 10px", marginTop: 18, flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-primary"
              style={{ minHeight: 44, padding: "0 clamp(12px, 3vw, 20px)", whiteSpace: "nowrap" }}
              onClick={() => {
                onOpenDetail({ ...movie, reason: undefined });
              }}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
                <circle cx="12" cy="12" r="10" fill="none" stroke="currentColor" strokeWidth="2" />
                <line x1="12" y1="8" x2="12" y2="12" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
                <circle cx="12" cy="16" r="1" fill="currentColor" />
              </svg>
              More info
            </button>
            {onWatchlist && (
              <button
                type="button"
                className="btn btn-secondary hero-watchlist-btn"
                style={{ minHeight: 44, padding: "0 clamp(12px, 2.5vw, 18px)", whiteSpace: "nowrap" }}
                aria-label={`Add ${movie.title} to watchlist`}
                onClick={(e) => {
                  emojiBurst(e.currentTarget, "watchlist");
                  onWatchlist(movie);
                }}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                  <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
                </svg>
                <span className="hero-btn-label">Watchlist</span>
              </button>
            )}
            {(onAction || onLike) && (
              <HeroReactionButton
                movie={movie}
                onAction={onAction}
                onLike={onLike}
              />
            )}
          </div>

          {/* Desktop: under the actions (phones/tablets show it below the
              hero instead — see HeroCarousel). */}
          {askTrailerConsent && <TrailerConsentPrompt className="hero-consent--inline" />}
        </motion.div>
      </div>
    </motion.div>
  );
}

/** One-time "may trailers autoplay?" prompt (ePrivacy: YouTube loads only
 *  after an explicit Allow). */
function TrailerConsentPrompt({ className }: { className: string }) {
  return (
    <div className={`hero-consent ${className}`} role="group" aria-label="Trailer autoplay">
      <span className="hero-consent-text">
        <svg className="hero-consent-icon" width="12" height="12" viewBox="0 0 24 24" fill="currentColor" aria-hidden>
          <polygon points="7 4 20 12 7 20 7 4" />
        </svg>
        Play trailer previews here? They stream from YouTube.
      </span>
      <span className="hero-consent-actions">
        <button type="button" className="hero-consent-btn is-primary" onClick={() => setTrailerConsent("granted")}>
          Allow
        </button>
        <button type="button" className="hero-consent-btn" onClick={() => setTrailerConsent("denied")}>
          Not now
        </button>
      </span>
    </div>
  );
}

function HeroReactionButton({
  movie,
  onAction,
  onLike,
}: {
  movie: Recommendation;
  onAction?: (movie: Recommendation, action: "dislike" | "like" | "love" | "watchlist") => void;
  onLike?: (movie: Recommendation) => void;
}) {
  const [isOpen, setIsOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const timeoutRef = useRef<NodeJS.Timeout | null>(null);

  const handleMouseEnter = () => {
    if (timeoutRef.current) clearTimeout(timeoutRef.current);
    setIsOpen(true);
  };

  const handleMouseLeave = () => {
    timeoutRef.current = setTimeout(() => {
      setIsOpen(false);
    }, 200);
  };

  // Close tray when clicking/tapping outside on touch/mobile screens
  useEffect(() => {
    if (!isOpen) return;
    const handleClickOutside = (e: MouseEvent | TouchEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setIsOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    document.addEventListener("touchstart", handleClickOutside, { passive: true });
    return () => {
      document.removeEventListener("mousedown", handleClickOutside);
      document.removeEventListener("touchstart", handleClickOutside);
    };
  }, [isOpen]);

  const handleSelect = (action: "dislike" | "like" | "love") => {
    setIsOpen(false);
    if (onAction) onAction(movie, action);
    else if (onLike) onLike(movie);
  };

  const handleTriggerClick = (e: React.MouseEvent) => {
    e.stopPropagation();
    setIsOpen((prev) => !prev);
  };

  return (
    <div
      ref={containerRef}
      className="shelf-reaction-group"
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      style={{ position: "relative", zIndex: 20 }}
    >
      <AnimatePresence>
        {isOpen && (
          <motion.div
            className="shelf-reaction-tray"
            initial={{ opacity: 0, y: 8, scale: 0.9, x: "-50%" }}
            animate={{ opacity: 1, y: 0, scale: 1, x: "-50%" }}
            exit={{ opacity: 0, y: 6, scale: 0.9, x: "-50%" }}
            transition={{ duration: 0.16, ease: "easeOut" }}
            style={{
              position: "absolute",
              bottom: "calc(100% + 10px)",
              left: "50%",
              pointerEvents: "auto",
              display: "flex",
              alignItems: "center",
              gap: 6,
              padding: "6px 10px",
              borderRadius: 999,
              background: "rgba(12, 14, 20, 0.96)",
              backdropFilter: "blur(16px)",
              WebkitBackdropFilter: "blur(16px)",
              border: "1px solid rgba(255, 255, 255, 0.2)",
              boxShadow: "0 12px 28px rgba(0, 0, 0, 0.65), 0 2px 8px rgba(0, 0, 0, 0.4)",
              zIndex: 50,
            }}
            role="group"
            aria-label="Reaction options"
          >
            <button
              type="button"
              className="shelf-reaction-item"
              aria-label={`Dislike ${movie.title}`}
              onClick={(e) => {
                e.stopPropagation();
                emojiBurst(e.currentTarget, "dislike");
                handleSelect("dislike");
              }}
              style={{ width: 36, height: 36, fontSize: 20 }}
            >
              <span aria-hidden>🙁</span>
              <span className="shelf-tooltip">Not for me</span>
            </button>
            <button
              type="button"
              className="shelf-reaction-item"
              aria-label={`Like ${movie.title}`}
              onClick={(e) => {
                e.stopPropagation();
                emojiBurst(e.currentTarget, "like");
                handleSelect("like");
              }}
              style={{ width: 36, height: 36, fontSize: 20 }}
            >
              <span aria-hidden>😀</span>
              <span className="shelf-tooltip">I like this</span>
            </button>
            <button
              type="button"
              className="shelf-reaction-item"
              aria-label={`Love ${movie.title}`}
              onClick={(e) => {
                e.stopPropagation();
                emojiBurst(e.currentTarget, "love");
                handleSelect("love");
              }}
              style={{ width: 36, height: 36, fontSize: 20 }}
            >
              <span aria-hidden>😍</span>
              <span className="shelf-tooltip">Love this!</span>
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      <button
        type="button"
        className="btn btn-secondary hero-rate-btn"
        style={{
          minHeight: 44,
          minWidth: 44,
          padding: "0 clamp(10px, 2vw, 16px)",
          display: "inline-flex",
          alignItems: "center",
          justifyContent: "center",
          gap: 6,
          borderRadius: 999,
          whiteSpace: "nowrap",
        }}
        aria-label={`Rate ${movie.title}`}
        aria-expanded={isOpen}
        onClick={handleTriggerClick}
      >
        <span aria-hidden style={{ fontSize: 18, lineHeight: 1 }}>😀</span>
        <span className="desktop-only" style={{ fontSize: 13, fontWeight: 600 }}>Rate</span>
      </button>
    </div>
  );
}
