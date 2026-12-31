"use client";

import { memo } from "react";
import { Score } from "@/design-system/components/Score";
import { emojiBurst } from "@/lib/emojiBurst";

export type QuickAction = "dislike" | "like" | "love" | "watchlist";
export type UserRating = "love" | "like" | "dislike" | null | undefined;

/** 142 → "2h 22m"; "" when the runtime is unknown. */
export function formatRuntime(minutes?: number | string | null): string {
  if (!minutes) return "";
  const num = typeof minutes === "number" ? minutes : parseFloat(String(minutes).replace(/[^\d.]/g, ""));
  if (!Number.isFinite(num) || num <= 0) return "";
  const h = Math.floor(num / 60);
  const m = Math.round(num % 60);
  return h > 0 ? `${h}h${m > 0 ? ` ${m}m` : ""}` : `${m}m`;
}

/**
 * The text under every poster, in three ranks:
 *
 *   Title            strongest; one line.
 *   IMDb · facts     quiet; one line. Facts are listed most important first
 *                    and one that does not fit is left out whole (the row
 *                    wraps and its second line is clipped), so a narrow card
 *                    reads "IMDb 7.6 · 2015" and never "2015 · Japan…".
 *   Why it's here    optional; marked with a spark so it reads as a reason,
 *                    not as one more fact.
 */
export const PosterCaption = memo(function PosterCaption({
  title,
  rating,
  facts,
  reason,
}: {
  title: string;
  /** IMDb rating as shown ("7.6"). */
  rating?: string | null;
  /** Most important first; empty strings are skipped. */
  facts: string[];
  reason?: string;
}) {
  const shown = facts.filter(Boolean);
  return (
    <div className="pc">
      <p className="pc-title" title={title}>{title}</p>
      {(rating || shown.length > 0) && (
        <p className="pc-meta">
          {rating && <Score source="imdb" value={rating} size="sm" />}
          {shown.map((f) => (
            <span key={f} className="pc-fact">{f}</span>
          ))}
        </p>
      )}
      {reason && (
        <p className="pc-reason" title={reason}>
          <svg className="pc-reason-mark" viewBox="0 0 12 12" aria-hidden>
            <path d="M6 0l1.4 4.6L12 6 7.4 7.4 6 12 4.6 7.4 0 6l4.6-1.4z" fill="currentColor" />
          </svg>
          <span>{reason}</span>
        </p>
      )}
    </div>
  );
});

const REACTIONS: { action: QuickAction; glyph: string; verb: string; tip: string }[] = [
  { action: "dislike", glyph: "🙁", verb: "Dislike", tip: "Not for me" },
  { action: "like", glyph: "😀", verb: "Like", tip: "I like this" },
  { action: "love", glyph: "😍", verb: "Love", tip: "Love this!" },
];

/** Click handler shared by every quick-action button: the click must not
 *  open the card underneath, and the emoji flies from the button. */
export function react(e: React.MouseEvent<HTMLElement>, action: QuickAction, onAction: (a: QuickAction) => void, burst = true) {
  e.stopPropagation();
  if (burst) emojiBurst(e.currentTarget, action);
  e.currentTarget.blur();
  onAction(action);
}

/** The three-emoji tray that opens above a "Rate" button. */
export function ReactionTray({ title, onAction, style }: { title: string; onAction: (a: QuickAction) => void; style?: React.CSSProperties }) {
  return (
    <div className="shelf-reaction-tray" role="group" aria-label="Reaction options" style={style}>
      {REACTIONS.map((r) => (
        <button
          key={r.action}
          type="button"
          className="shelf-reaction-item"
          aria-label={`${r.verb} ${title}`}
          onClick={(e) => react(e, r.action, onAction)}
        >
          <span aria-hidden>{r.glyph}</span>
          <span className="shelf-tooltip">{r.tip}</span>
        </button>
      ))}
    </div>
  );
}

const RATED: Record<"love" | "like" | "dislike", { glyph: string; tip: string; className: string }> = {
  love: { glyph: "😍", tip: "Loved!", className: "shelf-action-btn--loved" },
  like: { glyph: "😀", tip: "Liked", className: "shelf-action-btn--liked" },
  dislike: { glyph: "🙁", tip: "Not for me", className: "shelf-action-btn--disliked" },
};

/** Rate + watchlist buttons that appear on a poster on hover. */
export function PosterQuickActions({
  title,
  userRating,
  isWatchlist = false,
  onAction,
  onMouseEnter,
}: {
  title: string;
  userRating?: UserRating;
  isWatchlist?: boolean;
  onAction: (a: QuickAction) => void;
  onMouseEnter?: (e: React.MouseEvent) => void;
}) {
  const rated = userRating ? RATED[userRating] : null;
  // The button toggles: a liked title goes to "not for me", anything else to "like".
  const next: QuickAction = userRating === "like" ? "dislike" : "like";
  return (
    <div className="shelf-card-actions" onMouseEnter={onMouseEnter}>
      <div className="shelf-reaction-group">
        <ReactionTray title={title} onAction={onAction} />
        <button
          type="button"
          className={`shelf-action-btn ${rated?.className ?? "shelf-action-btn--reaction"}`}
          aria-label={`Rate ${title}`}
          onClick={(e) => react(e, next, onAction, next === "like")}
        >
          <span aria-hidden style={{ fontSize: 16 }}>{rated?.glyph ?? "😀"}</span>
          <span className="shelf-tooltip">{rated?.tip ?? "Rate"}</span>
        </button>
      </div>
      <button
        type="button"
        className={`shelf-action-btn shelf-action-btn--watchlist${isWatchlist ? " shelf-action-btn--watchlisted" : ""}`}
        aria-label={isWatchlist ? `Remove ${title} from watchlist` : `Add ${title} to watchlist`}
        onClick={(e) => react(e, "watchlist", onAction, !isWatchlist)}
      >
        <svg width="14" height="14" viewBox="0 0 24 24" fill={isWatchlist ? "currentColor" : "none"} stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
          <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z" />
        </svg>
        <span className="shelf-tooltip">{isWatchlist ? "In Watchlist" : "Add to Watchlist"}</span>
      </button>
    </div>
  );
}
