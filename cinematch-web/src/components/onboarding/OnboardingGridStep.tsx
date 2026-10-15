"use client";

import { memo, useRef, useState } from "react";
import { motion } from "framer-motion";
import MobileMenu from "@/components/MobileMenu";
import { ONBOARDING_GRID_MIN_PICKS, recommendationId, tmdbSrcSet, type Movie } from "@/lib/api";
import { usePoster } from "@/lib/usePoster";
import { useInViewOnce } from "@/lib/useInView";

/** Picks past this add little; the counter stops nudging for more. */
const SUGGESTED_PICKS = 10;

/**
 * Onboarding, poster-grid version: a grid of well-known, well-rated titles
 * in the user's languages and genres; they tap the ones they love (at least
 * ONBOARDING_GRID_MIN_PICKS). Much quicker than rating 24 cards one by one,
 * and nothing is inferred from titles left unpicked.
 */
export default function OnboardingGridStep({
  movies,
  loading,
  loadFailed,
  onRetry,
  submitting,
  loadingMore,
  canLoadMore,
  error,
  onSubmit,
  onLoadMore,
  onBack,
  onSwitchToSwipe,
  onLogout,
}: {
  movies: Movie[] | null;
  loading: boolean;
  /** Building the grid failed (backend asleep, network): offer a retry. */
  loadFailed: boolean;
  onRetry: () => void;
  submitting: boolean;
  loadingMore: boolean;
  canLoadMore: boolean;
  error: string | null;
  onSubmit: (picks: number[]) => void;
  onLoadMore: () => void;
  onBack: () => void;
  onSwitchToSwipe: () => void;
  onLogout: () => void;
}) {
  const [picked, setPicked] = useState<number[]>([]);
  const count = picked.length;
  const remaining = Math.max(0, ONBOARDING_GRID_MIN_PICKS - count);
  const ready = remaining === 0;

  const toggle = (id: number) => {
    setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));
  };

  const hint = !ready
    ? `Pick ${remaining} more`
    : count < SUGGESTED_PICKS
      ? `${count} picked · more picks, sharper recommendations`
      : `${count} picked`;

  return (
    <div className="ob-grid-page">
      <div aria-hidden className="ob-grid-glow" />

      <header className="ob-grid-header">
        <button type="button" className="ob-grid-back" onClick={onBack} aria-label="Back to languages and genres">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <polyline points="15 18 9 12 15 6" />
          </svg>
        </button>
        <span className="h-page--brand" style={{ fontSize: 17, fontWeight: 800, letterSpacing: "-0.03em" }}>CineMatch</span>
        <MobileMenu onLogout={onLogout} />
      </header>

      <div className="ob-grid-scroll hide-scrollbar">
        <div className="ob-grid-intro">
          <p className="ob-grid-eyebrow">Last step</p>
          <h1 className="ob-grid-title">Pick movies you love</h1>
          <p className="ob-grid-sub">
            Tap at least {ONBOARDING_GRID_MIN_PICKS}. Haven&rsquo;t seen something? Just skip it.
          </p>
        </div>

        {loadFailed ? (
          <div className="ob-grid-empty">
            <p style={{ margin: "0 0 14px" }}>We couldn&rsquo;t load movies just now.</p>
            <button type="button" className="ob-grid-more-btn" onClick={onRetry}>Try again</button>
          </div>
        ) : (
        <div className="ob-grid" role="group" aria-label="Movies to pick from">
          {loading || !movies
            ? Array.from({ length: 18 }, (_, i) => <div key={i} className="ob-tile-skeleton skeleton-shimmer" aria-hidden />)
            : movies.map((m) => {
                const id = recommendationId(m);
                return <GridTile key={id} movie={m} picked={picked.includes(id)} onToggle={toggle} />;
              })}
        </div>
        )}

        {!loading && movies && movies.length === 0 && (
          <p className="ob-grid-empty">
            We couldn&rsquo;t find titles for these filters. Go back and add a language or genre.
          </p>
        )}

        {!loading && movies && movies.length > 0 && canLoadMore && (
          <div className="ob-grid-more">
            <button type="button" className="ob-grid-more-btn" onClick={onLoadMore} disabled={loadingMore}>
              {loadingMore ? "Finding more…" : "Show more movies"}
            </button>
          </div>
        )}

        <div className="ob-grid-switch">
          <button type="button" onClick={onSwitchToSwipe}>
            Prefer to rate one card at a time? Switch to swiping
          </button>
        </div>
      </div>

      <footer className="ob-grid-footer">
        <div className="ob-grid-footer-inner">
          <span className="ob-grid-count" aria-live="polite">
            {error ?? hint}
          </span>
          <motion.button
            type="button"
            whileTap={ready && !submitting ? { scale: 0.98 } : undefined}
            className="ob-grid-continue"
            disabled={!ready || submitting}
            onClick={() => onSubmit(picked)}
          >
            {submitting ? "Building your feed…" : "Continue"}
          </motion.button>
        </div>
      </footer>
    </div>
  );
}

const GridTile = memo(function GridTile({
  movie,
  picked,
  onToggle,
}: {
  movie: Movie;
  picked: boolean;
  onToggle: (id: number) => void;
}) {
  const id = recommendationId(movie);
  const ref = useRef<HTMLButtonElement>(null);
  const inView = useInViewOnce(ref, "300px");
  const poster = usePoster(movie.poster_path, id, "w342", movie.original_language, inView);
  const [loaded, setLoaded] = useState(false);
  const year = movie.year ? String(movie.year) : "";

  return (
    <button
      ref={ref}
      type="button"
      className={`ob-tile${picked ? " is-picked" : ""}`}
      aria-pressed={picked}
      aria-label={`${movie.title}${year ? ` (${year})` : ""}`}
      onClick={() => onToggle(id)}
    >
      <span className={`ob-tile-art${loaded ? " is-loaded" : ""}`}>
        {inView && (
          <img
            src={poster}
            alt=""
            srcSet={tmdbSrcSet(poster, [185, 342])}
            sizes="(max-width: 639px) 31vw, 160px"
            width={342}
            height={513}
            loading="lazy"
            decoding="async"
            draggable={false}
            onLoad={() => setLoaded(true)}
            onError={(e) => {
              setLoaded(true);
              if (!e.currentTarget.src.endsWith("/poster_placeholder.svg")) {
                e.currentTarget.removeAttribute("srcset"); // srcset would win over src
                e.currentTarget.src = "/poster_placeholder.svg";
              }
            }}
          />
        )}
        <span className="ob-tile-check" aria-hidden>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="20 6 9 17 4 12" />
          </svg>
        </span>
      </span>
      <span className="ob-tile-title">{movie.title}</span>
      {year && <span className="ob-tile-year">{year}</span>}
    </button>
  );
});
