"use client";

import { motion } from "framer-motion";
import { spring } from "@/lib/motion";
import { languageLabel, type Recommendation } from "@/lib/api";
import { AwardPill, PosterScore } from "@/design-system/components/Score";
import type { AwardKey } from "@/lib/film-extras-core";
import { ReactionTray, react, type QuickAction } from "@/components/PosterCaption";

const NOW_MS = new Date().getTime();

/**
 * The card that grows out of a poster after the pointer rests on it
 * (desktop only): backdrop, facts, synopsis, and the same actions as the
 * poster. Rendered in a portal by the poster card, which owns the timing.
 */
export default function HoverPreview({
  movie,
  coords,
  image,
  imdb,
  award,
  rank,
  year,
  runtime,
  onOpen,
  onQuick,
  onEnter,
  onLeave,
}: {
  movie: Recommendation;
  coords: { top: number; left: number; width: number };
  image: string;
  imdb?: string | null;
  award?: { award: AwardKey; year?: number | null } | null;
  rank?: number;
  year: string;
  runtime: string;
  onOpen: () => void;
  onQuick?: (action: QuickAction) => void;
  onEnter: () => void;
  onLeave: () => void;
}) {
  const genres = movie.genres?.length ? movie.genres.slice(0, 3) : movie.primary_genre ? [movie.primary_genre] : [];

  return (
      <motion.div
        initial={{ opacity: 0, scale: 0.92, y: 16, filter: "blur(8px)" }}
        animate={{ opacity: 1, scale: 1, y: 0, filter: "blur(0px)" }}
        exit={{ opacity: 0, scale: 0.94, y: 8, transition: { duration: 0.22 } }}
        transition={{ ...spring.smooth, opacity: { duration: 0.3, ease: "easeOut" }, filter: { duration: 0.4, ease: [0.16, 1, 0.3, 1] } }}
        onMouseEnter={onEnter}
        onMouseLeave={onLeave}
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
          onClick={onOpen}
        >
          <img
            src={image}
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
            onClick={onOpen}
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
            ) : year ? (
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
                {year}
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
            {runtime && (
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
                {runtime}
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
              onClick={onOpen}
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

            {onQuick && (
              <>
                <div className="shelf-reaction-group" style={{ position: "relative" }}>
                  <ReactionTray title={movie.title} onAction={onQuick} style={{ bottom: "44px" }} />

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
                    onClick={(e) => react(e, "like", onQuick)}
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
                  onClick={(e) => react(e, "watchlist", onQuick)}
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
  );
}
