"use client";

import { memo, useCallback, useRef, useState } from "react";
import { motion, AnimatePresence, type Transition } from "framer-motion";
import { usePoster } from "@/lib/usePoster";
import { useInViewOnce } from "@/lib/useInView";
import { emojiBurst } from "@/lib/emojiBurst";
import { recommendationId, tmdbSrcSet, type Movie, type Recommendation, type ExploreMovie } from "@/lib/api";
import { StatusBadge, PosterInfo, CardCaption } from "./MovieCard.parts";
import { AwardPill } from "@/design-system/components/Score";
import { useAward } from "@/lib/awards";
import { useImdbRating } from "@/lib/imdbRatings";
export type QuickAction = "dislike" | "like" | "love" | "watchlist";
export type ActionType = QuickAction;

type MovieLike = Movie | Recommendation | ExploreMovie;

type MotionDivProps = {
  ref: React.RefObject<HTMLDivElement | null>;
  onMouseEnter: () => void;
  onMouseLeave: () => void;
  onFocus: () => void;
  onBlur: () => void;
  onKeyDown: (e: React.KeyboardEvent<HTMLDivElement>) => void;
  tabIndex: number;
  role: "button" | undefined;
  "aria-label": string | undefined;
  whileHover: React.CSSProperties | undefined;
  transition: Transition;
  className: string;
  style: React.CSSProperties;
  children: React.ReactNode;
};

export interface MovieCardProps {
  movie: MovieLike;
  priority?: boolean;
  className?: string;
  compact?: boolean;
  overlay?: boolean;
  noLayout?: boolean;
  showFullDate?: boolean;
  userRating?: "love" | "like" | "dislike" | null;
  isWatchlist?: boolean;
  onQuickAction?: (movie: MovieLike, action: ActionType) => void;
}

const baseCardStyle: React.CSSProperties = {
  position: "relative",
};

const posterFrameStyle = (compact: boolean): React.CSSProperties => ({
  position: "relative",
  width: "100%",
  aspectRatio: "2 / 3",
  borderRadius: compact ? "14px" : "var(--radius-poster)",
  overflow: "hidden",
  background: "linear-gradient(110deg, rgba(255, 255, 255, 0.02) 20%, rgba(255, 255, 255, 0.07) 50%, rgba(255, 255, 255, 0.02) 80%)",
  backgroundSize: "200% 100%",
  animation: "shimmer 2s ease-in-out infinite",
  isolation: "isolate",
});

const imageStyle: React.CSSProperties = {
  position: "absolute",
  inset: 0,
  width: "100%",
  height: "100%",
  objectFit: "cover",
  transition: "transform var(--dur-spring) var(--ease-spring)",
};

// Restrained hover: a slight lift of the artwork only (the whole card used
// to lift *and* scale on top of the artwork's own lift).
const hoverStyle: React.CSSProperties = {
  zIndex: 30,
};

const overlayCardStyle: React.CSSProperties = {
  display: "flex",
  flexDirection: "column",
  alignItems: "center",
  justifyContent: "center",
  width: "100%",
  height: "100%",
};

const gradientOverlay: React.CSSProperties = {
  position: "absolute",
  inset: 0,
  background: "linear-gradient(180deg, transparent 40%, rgba(0,0,0,0.6) 100%)",
  pointerEvents: "none",
  zIndex: 2,
};

export const MovieCard = memo(function MovieCard({
  movie,
  priority = false,
  className = "",
  compact = false,
  overlay = false,
  showFullDate = false,
  userRating,
  isWatchlist = false,
  onQuickAction,
}: MovieCardProps) {
  const posterSize = compact ? "w342" : "w500";
  const cardRef = useRef<HTMLDivElement>(null);
  // Defer the English-art / missing-poster lookup until the card nears the
  // viewport — long Explore/Likes grids no longer fire one request per card
  // on mount.
  const nearViewport = useInViewOnce(cardRef, "400px");
  const poster = usePoster(movie.poster_path, recommendationId(movie), posterSize, movie.original_language, priority || nearViewport);

  // IMDb only (looked up once the card nears the viewport when the card's
  // data has none); a TMDB average is never shown in its place.
  const tmdbId = recommendationId(movie);
  const imdb = useImdbRating(tmdbId, "imdb_rating" in movie ? (movie.imdb_rating as number | undefined) : undefined, priority || nearViewport);
  const award = useAward(tmdbId);

  const [imgLoaded, setImgLoaded] = useState(false);

  const handleHoverStart = useCallback(() => {
    if (cardRef.current) cardRef.current.style.zIndex = "30";
  }, []);

  const handleHoverEnd = useCallback(() => {
    if (cardRef.current) cardRef.current.style.zIndex = "";
  }, []);

  // Enter/Space must do what the card announces ("View details"): forward a
  // click so the parent's open handler runs. It used to fire a "like",
  // silently rating movies for keyboard users.
  const handleKeyDown = useCallback((e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return; // a quick-action button has focus
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      e.currentTarget.click();
    }
  }, []);

  const cardContainerStyle: React.CSSProperties = overlay
    ? { ...overlayCardStyle, borderRadius: compact ? "14px" : "var(--radius-poster)" }
    : { ...baseCardStyle };

  const springTransition: Transition = { type: "spring", stiffness: 350, damping: 22 };
  const springTransitionOverlay: Transition = { type: "spring", stiffness: 300, damping: 20 };

  const cardMotionProps = overlay
    ? { whileHover: { scale: 1.03, y: -4 }, transition: springTransitionOverlay }
    : { whileHover: hoverStyle, transition: springTransition };

  const tabIndex = onQuickAction ? 0 : -1;
  const role = onQuickAction ? "button" : undefined;
  const ariaLabel = onQuickAction ? `View details for ${movie.title}` : undefined;

  const posterFrame = (
    <motion.div
      className={`card-poster-frame${imgLoaded ? " is-loaded" : ""}`}
      style={posterFrameStyle(compact)}
      whileHover={overlay ? { scale: 1.03, y: -4 } : { y: -3 }}
      transition={springTransition}
    >
      <img
        src={poster}
        alt={movie.title}
        // Grid cards are ~110-240 CSS px; the onboarding card (overlay) is
        // large. The browser picks the smallest rendition that stays sharp.
        srcSet={tmdbSrcSet(poster, [185, 342, 500])}
        sizes={overlay ? "(max-width: 640px) 86vw, 420px" : "(max-width: 640px) 34vw, 240px"}
        width={compact ? 342 : 500}
        height={compact ? 513 : 750}
        loading={priority ? "eager" : "lazy"}
        decoding="async"
        onLoad={() => setImgLoaded(true)}
        style={{
          ...imageStyle,
          opacity: imgLoaded ? 1 : 0,
          transition: "opacity 280ms ease, transform var(--dur-spring) var(--ease-spring)",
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
      {/* Overlay (onboarding) cards keep their status badge on the art;
          grid cards carry status and rating in the caption below instead. */}
      {overlay && <StatusBadge movie={movie} />}
      {!overlay && award && <AwardPill award={award.award} year={award.year} />}

      {/* Persistent Action Badges on Poster */}
      {!overlay && (userRating || isWatchlist) && (
        <div className="poster-badges-group">
          {userRating && (
            <span
              className="poster-action-badge"
              title={userRating === "love" ? "Loved" : userRating === "like" ? "Liked" : "Not for me"}
            >
              <span aria-hidden>{userRating === "love" ? "😍" : userRating === "like" ? "😀" : "🙁"}</span>
            </span>
          )}
          {isWatchlist && (
            <span
              className="poster-action-badge"
              title="In Watchlist"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
              </svg>
            </span>
          )}
        </div>
      )}

      {/* Quick Actions on Poster on Hover */}
      {onQuickAction && !overlay && (
        <div className="shelf-card-actions" style={{ zIndex: 12 }}>
          <div className="shelf-reaction-group">
            <div className="shelf-reaction-tray" role="group" aria-label="Reaction options">
              <button
                type="button"
                className="shelf-reaction-item"
                aria-label={`Dislike ${movie.title}`}
                onClick={(e) => {
                  e.stopPropagation();
                  emojiBurst(e.currentTarget, "dislike");
                  e.currentTarget.blur();
                  onQuickAction(movie, "dislike");
                }}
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
                  e.currentTarget.blur();
                  onQuickAction(movie, "like");
                }}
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
                  e.currentTarget.blur();
                  onQuickAction(movie, "love");
                }}
              >
                <span aria-hidden>😍</span>
                <span className="shelf-tooltip">Love this!</span>
              </button>
            </div>

            <button
              type="button"
              className={`shelf-action-btn ${
                userRating === "love"
                  ? "shelf-action-btn--loved"
                  : userRating === "like"
                  ? "shelf-action-btn--liked"
                  : userRating === "dislike"
                  ? "shelf-action-btn--disliked"
                  : "shelf-action-btn--reaction"
              }`}
              aria-label={`Rate ${movie.title}`}
              onClick={(e) => {
                e.stopPropagation();
                e.currentTarget.blur();
                onQuickAction(movie, userRating === "like" ? "dislike" : "like");
              }}
            >
              <span aria-hidden style={{ fontSize: 16 }}>
                {userRating === "love" ? "😍" : userRating === "like" ? "😀" : userRating === "dislike" ? "🙁" : "😀"}
              </span>
              <span className="shelf-tooltip">
                {userRating === "love" ? "Loved!" : userRating === "like" ? "Liked" : userRating === "dislike" ? "Not for me" : "Rate"}
              </span>
            </button>
          </div>

          <button
            type="button"
            className={`shelf-action-btn shelf-action-btn--watchlist ${isWatchlist ? "shelf-action-btn--watchlisted" : ""}`}
            aria-label={isWatchlist ? `Remove ${movie.title} from watchlist` : `Add ${movie.title} to watchlist`}
            onClick={(e) => {
              e.stopPropagation();
              if (!isWatchlist) emojiBurst(e.currentTarget, "watchlist");
              e.currentTarget.blur();
              onQuickAction(movie, "watchlist");
            }}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill={isWatchlist ? "currentColor" : "none"} stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
            </svg>
            <span className="shelf-tooltip">{isWatchlist ? "In Watchlist" : "Add to Watchlist"}</span>
          </button>
        </div>
      )}
      {overlay && (
        <>
          <div style={gradientOverlay} />
          <PosterInfo movie={movie} showFullDate={showFullDate} />
        </>
      )}
    </motion.div>
  );

  const renderCard = (props: MotionDivProps) => {
    const motionProps: Record<string, unknown> = {
      ref: props.ref,
      onMouseEnter: props.onMouseEnter,
      onMouseLeave: props.onMouseLeave,
      onFocus: props.onFocus,
      onBlur: props.onBlur,
      onKeyDown: props.onKeyDown,
      tabIndex: props.tabIndex,
      role: props.role,
      "aria-label": props["aria-label"],
      whileHover: props.whileHover,
      transition: props.transition,
      className: props.className,
      style: props.style,
    };
    return <motion.div {...motionProps}>{props.children}</motion.div>;
  };

  if (overlay) {
    return renderCard({
      ref: cardRef,
      onMouseEnter: handleHoverStart,
      onMouseLeave: handleHoverEnd,
      onFocus: handleHoverStart,
      onBlur: handleHoverEnd,
      onKeyDown: handleKeyDown,
      tabIndex,
      role,
      "aria-label": ariaLabel,
      whileHover: cardMotionProps.whileHover,
      transition: cardMotionProps.transition,
      className: `relative flex flex-col items-center justify-center no-select w-full h-full ${className}`,
      style: cardContainerStyle,
      children: (
        <>
          {posterFrame}
          <AnimatePresence>
            {false && null}
          </AnimatePresence>
        </>
      ),
    });
  }

  return renderCard({
    ref: cardRef,
    onMouseEnter: handleHoverStart,
    onMouseLeave: handleHoverEnd,
    onFocus: handleHoverStart,
    onBlur: handleHoverEnd,
    onKeyDown: handleKeyDown,
    tabIndex,
    role,
    "aria-label": ariaLabel,
    whileHover: cardMotionProps.whileHover,
    transition: cardMotionProps.transition,
    className: `card-hover relative flex flex-col items-center no-select ${className}`,
    style: cardContainerStyle,
    children: (
      <>
        {posterFrame}
        <CardCaption movie={movie} rating={imdb} />
      </>
    ),
  });
});

MovieCard.displayName = "MovieCard";

export default MovieCard;