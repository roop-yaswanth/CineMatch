"use client";

import { useEffect, useState } from "react";

import { formatCountdown, pendingAirings, type NextEpisodeView } from "@/lib/anilist-core";

/**
 * The show page's "Next episode" panel, one design for every source:
 * TMDB (a calendar day), AniList (exact time, anime) and TVmaze (exact time,
 * other shows). Monochrome glass: a calendar tile, the episode, when it
 * airs in the viewer's time zone, and a countdown pill; the source that
 * gave the exact time is credited in small print.
 */

const monthFormat = new Intl.DateTimeFormat(undefined, { month: "short" });
const weekdayTime = new Intl.DateTimeFormat(undefined, { weekday: "long", hour: "numeric", minute: "2-digit" });
const weekdayDate = new Intl.DateTimeFormat(undefined, { weekday: "long", month: "long", day: "numeric" });
const laterFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });

/** Seconds since the epoch, refreshed every minute while mounted. */
export function useNowSeconds(): number {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now() / 1000), 60_000);
    return () => window.clearInterval(t);
  }, []);
  return now;
}

/** "Today", "Tomorrow", "In 3 days", or null once it is in the past. */
function daysAway(day: Date, now: Date): string | null {
  const start = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const n = Math.round((start(day) - start(now)) / 86_400_000);
  if (n < 0) return null;
  if (n === 0) return "Today";
  if (n === 1) return "Tomorrow";
  return `In ${n} days`;
}

export interface NextEpisodeCardProps {
  /** "S10 · E1". */
  label: string;
  name?: string | null;
  /** Exact air time (seconds since the epoch), when a source knows it. */
  airingAt?: number | null;
  /** Otherwise the local calendar day (TMDB); null = not announced. */
  day?: Date | null;
  /** Set ("Thursdays 8:00 PM") when episodes come weekly; shown as "· Weekly". */
  weekly?: string | null;
  later?: Array<{ label: string; airingAt: number }>;
  /** Credit for an exact time from another source. */
  source?: { label: string; url: string };
}

export function NextEpisodeCard({ label, name, airingAt, day, weekly, later = [], source }: NextEpisodeCardProps) {
  const now = useNowSeconds();
  const date = airingAt ? new Date(airingAt * 1000) : day ?? null;
  const when = airingAt ? weekdayTime.format(date!) : date ? weekdayDate.format(date) : "Air date not announced";
  const pill = airingAt ? formatCountdown(airingAt - now) : date ? daysAway(date, new Date(now * 1000)) : null;

  return (
    <section className="tv-next" aria-label="Next episode">
      <div className="tv-next-cal" aria-hidden>
        {date ? (
          <>
            <span className="tv-next-cal-m">{monthFormat.format(date)}</span>
            <span className="tv-next-cal-d">{date.getDate()}</span>
          </>
        ) : (
          <span className="tv-next-cal-m">TBA</span>
        )}
      </div>
      <div className="tv-next-body">
        <span className="tv-next-top">
          <span className="tv-next-eyebrow">Next episode · {label}</span>
          {pill && <span className="tv-next-pill">{pill === "now" ? "Airing now" : pill.charAt(0).toUpperCase() + pill.slice(1)}</span>}
        </span>
        {name && <span className="tv-next-title">{name}</span>}
        <span className="tv-next-when">
          {/* The slot ("Thursdays 8:00 PM") repeats the time above, so a
              weekly show just says so. */}
          <span>
            {when}
            {weekly ? " · Weekly" : ""}
          </span>
        </span>
        {source && (
          <a className="tv-next-foot" href={source.url} target="_blank" rel="noopener noreferrer">
            Times from {source.label}
          </a>
        )}
        {later.length > 0 && (
          <ul className="tv-next-later" aria-label="Later episodes">
            {later.map((l) => (
              <li key={l.airingAt}>
                <span>{l.label}</span>
                <span>{laterFormat.format(new Date(l.airingAt * 1000))}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </section>
  );
}

/**
 * An exact schedule (AniList or TVmaze). The page can stay open past an
 * airing: it moves on to the next scheduled one, and back to `fallback`
 * (TMDB's day) when none is left.
 */
export function ScheduledNextEpisode({
  view,
  fallback = null,
  source,
}: {
  view: NextEpisodeView;
  fallback?: React.ReactNode;
  source?: { label: string; url: string };
}) {
  const now = useNowSeconds();
  const [cur, ...rest] = pendingAirings(view, now);
  if (!cur) return <>{fallback}</>;
  return (
    <NextEpisodeCard
      label={cur.label}
      name={cur.name}
      airingAt={cur.airingAt}
      weekly={view.weekly}
      later={rest}
      source={source}
    />
  );
}
