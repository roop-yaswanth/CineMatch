"use client";

import { memo } from "react";

import { AWARDS, type AwardKey } from "@/lib/film-extras-core";
import { useAward } from "@/lib/awards";

/**
 * Ratings and awards: the one way CineMatch shows a score or a prize.
 *
 * Rules (keep them when adding a surface):
 * - A score always carries its source's mark, never a bare ★: the reader
 *   must know whose number it is. Only IMDb, Rotten Tomatoes (Tomatometer)
 *   and Letterboxd are shown.
 * - IMDb is first, always, and comes from our own data (catalog or live
 *   IMDb), so it is there even when the other sources are down; theirs land
 *   to its right, so nothing moves under the reader. A TMDB average is never
 *   shown in IMDb's place.
 * - Scores are display-only (IMDb-only quality policy): never a gate, sort
 *   key or tiebreaker.
 * - Sizes: "lg" the movie/show sheet, "md" hero, "sm" captions under
 *   posters, `PosterScore` the chip on artwork.
 * - Awards are one squared pill (`AwardPill`): the highest award a film won
 *   (lib/film-extras-core.ts AWARDS order), on any poster of that film.
 *
 * Styles: globals.css, "Ratings & awards design system" (.ds-*).
 */

export type ScoreSourceKey = "imdb" | "tomatoes" | "letterboxd";

const SOURCE_NAME: Record<ScoreSourceKey, string> = {
  imdb: "IMDb",
  tomatoes: "Rotten Tomatoes",
  letterboxd: "Letterboxd",
};

/* ── Marks ────────────────────────────────────────────────────────────── */

/** IMDb's yellow wordmark block, drawn in type so it stays crisp at any size. */
function ImdbMark() {
  return (
    <span className="ds-mark ds-mark-imdb" aria-hidden>
      IMDb
    </span>
  );
}

/** Tomatometer: tomato when fresh (≥ 60%), green splat when rotten. */
function TomatoMark({ fresh = true }: { fresh?: boolean }) {
  return fresh ? (
    <svg className="ds-mark ds-mark-icon" viewBox="0 0 24 24" aria-hidden>
      <ellipse cx="12" cy="14.2" rx="9" ry="8.3" fill="#FA320A" />
      <ellipse cx="8.6" cy="11.4" rx="2.1" ry="1.3" fill="#FF7A57" opacity="0.55" transform="rotate(-28 8.6 11.4)" />
      <path
        d="M12 7.6c-.7-1.9-2.4-3.1-4.5-3.2.9.7 1.5 1.6 1.7 2.6-1.4-.4-2.9-.1-4 .9 1.5.1 2.9.8 3.8 1.9L12 8.5l3 1.3c.9-1.1 2.3-1.8 3.8-1.9-1.1-1-2.6-1.3-4-.9.2-1 .8-1.9 1.7-2.6-2.1.1-3.8 1.3-4.5 3.2z"
        fill="#00A82D"
      />
    </svg>
  ) : (
    <svg className="ds-mark ds-mark-icon" viewBox="0 0 24 24" aria-hidden>
      <path
        d="M12 2.8l1.7 3.6 3.6-1.6-.7 3.9 3.9.8-3 2.6 2.6 3-3.9.4.4 3.9-3.4-1.9L12 21l-1.6-3.5L7 19.4l.4-3.9-3.9-.4 2.6-3-3-2.6 3.9-.8-.7-3.9 3.6 1.6z"
        fill="#0AC855"
      />
    </svg>
  );
}

/** Letterboxd's three dots. */
function LetterboxdMark() {
  return (
    <svg className="ds-mark ds-mark-icon ds-mark-lb" viewBox="0 0 34 13" aria-hidden>
      <circle cx="6.5" cy="6.5" r="6" fill="#FF8000" />
      <circle cx="27.5" cy="6.5" r="6" fill="#40BCF4" />
      <circle cx="17" cy="6.5" r="6" fill="#00E054" />
    </svg>
  );
}

export function ScoreMark({ source, fresh }: { source: ScoreSourceKey; fresh?: boolean }) {
  if (source === "imdb") return <ImdbMark />;
  if (source === "tomatoes") return <TomatoMark fresh={fresh} />;
  return <LetterboxdMark />;
}

/* ── Score ────────────────────────────────────────────────────────────── */

export interface ScoreProps {
  source: ScoreSourceKey;
  /** As shown: "9.1", "94%", "4.5". */
  value: string;
  /** Tomatometer only. */
  fresh?: boolean;
  href?: string | null;
  size?: "lg" | "md" | "sm";
  /** Extra detail for the tooltip ("2.7M ratings"). */
  detail?: string;
}

/** A mark and its number, flat: no pill, no box. Links out when `href` is set. */
export const Score = memo(function Score({ source, value, fresh, href, size = "lg", detail }: ScoreProps) {
  const label = `${SOURCE_NAME[source]} ${value}${detail ? ` (${detail})` : ""}`;
  const body = (
    <>
      <ScoreMark source={source} fresh={fresh} />
      <span className="ds-score-value">{value}</span>
    </>
  );
  return href ? (
    <a className="ds-score" data-size={size} data-source={source} href={href} target="_blank" rel="noopener noreferrer" title={label} aria-label={label}>
      {body}
    </a>
  ) : (
    <span className="ds-score" data-size={size} data-source={source} title={label} aria-label={label}>
      {body}
    </span>
  );
});

/** Scores in the fixed order IMDb → Rotten Tomatoes → Letterboxd. */
export function ScoreRow({ scores, size = "lg", className }: { scores: ScoreProps[]; size?: ScoreProps["size"]; className?: string }) {
  const order: ScoreSourceKey[] = ["imdb", "tomatoes", "letterboxd"];
  const shown = order.flatMap((src) => scores.filter((s) => s.source === src).slice(0, 1));
  if (shown.length === 0) return null;
  return (
    <div className={`ds-score-row${className ? ` ${className}` : ""}`} data-size={size} role="group" aria-label="Ratings">
      {shown.map((s) => (
        <Score key={s.source} {...s} size={size} />
      ))}
    </div>
  );
}

/** The IMDb chip on artwork (cards, rails). Glass, top-right by default. */
export const PosterScore = memo(function PosterScore({ value, className }: { value: string; className?: string }) {
  return (
    <span className={`ds-poster-score${className ? ` ${className}` : ""}`} aria-label={`IMDb ${value}`}>
      <ImdbMark />
      <span>{value}</span>
    </span>
  );
});

/* ── Award pill ───────────────────────────────────────────────────────── */

function Laurel() {
  return (
    <svg className="ds-award-icon" viewBox="0 0 16 16" aria-hidden>
      <path
        d="M4.2 13.5C2.4 12.2 1.4 10 1.6 7.7M2 6.1c.1-1.2.6-2.3 1.4-3.1M11.8 13.5c1.8-1.3 2.8-3.5 2.6-5.8M14 6.1c-.1-1.2-.6-2.3-1.4-3.1M6 14.4c.6.2 1.3.3 2 .3s1.4-.1 2-.3"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
      />
      <path d="M8 3.6l1.1 2.2 2.4.3-1.8 1.7.5 2.4L8 9l-2.2 1.2.5-2.4-1.8-1.7 2.4-.3z" fill="currentColor" />
    </svg>
  );
}

export interface AwardPillProps {
  award: AwardKey;
  year?: number | null;
  /** "poster": absolutely placed on artwork (top-left). "inline": in text flow. */
  placement?: "poster" | "inline";
  size?: "sm" | "md";
}

/** Squared pill naming the film's award: "Best Picture", "Palme d'Or". */
export const AwardPill = memo(function AwardPill({ award, year, placement = "poster", size = "sm" }: AwardPillProps) {
  const a = AWARDS[award];
  const title = `${a.name}${year ? `, ${year}` : ""}`;
  return (
    <span className="ds-award" data-placement={placement} data-size={size} title={title} aria-label={`Won the ${title}`}>
      <Laurel />
      <span>{a.badge}</span>
    </span>
  );
});

/** The award pill for a TMDB id, when that film won one (renders nothing otherwise). */
export function AwardBadge({ tmdbId, placement, size }: { tmdbId: number | null | undefined } & Pick<AwardPillProps, "placement" | "size">) {
  const award = useAward(tmdbId);
  return award ? <AwardPill award={award.award} year={award.year} placement={placement} size={size} /> : null;
}
