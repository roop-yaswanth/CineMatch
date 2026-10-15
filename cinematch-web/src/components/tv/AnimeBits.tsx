"use client";

import { useEffect, useState, type ReactNode, type RefObject } from "react";

import { posterUrl } from "@/lib/api";
import {
  compactCount,
  formatCountdown,
  formatLabel,
  matchCastMember,
  pendingAirings,
  type AnimeCharacter,
  type AnimeLink,
  type AnimeShowData,
  type NextEpisodeView,
} from "@/lib/anilist-core";
import type { ShowSeed, TvCastMember } from "@/lib/tv";
import type { DetailMovie } from "@/components/modals/MovieDetailModal";

/**
 * Show-page pieces that only anime get, from AniList data (see
 * lib/anilist-core.ts). Each renders nothing when it has nothing to show,
 * so a sparse AniList entry never leaves an empty box behind.
 */

/* ── Badges and tags (under the genres) ───────────────────────────────── */

/**
 * `compact` (phones): members and ranks share one wrapped row of smaller
 * pills, and the tags are a single "•"-separated line instead of chips.
 */
export function AnimeBadges({ anime, compact = false }: { anime: AnimeShowData; compact?: boolean }) {
  const badges = [
    ...(anime.popularity ? [`${compactCount(anime.popularity)} members`] : []),
    ...anime.rankings,
  ];
  if (badges.length === 0 && anime.tags.length === 0) return null;
  return (
    <div className="tv-anime-badges-wrap" data-compact={compact ? "" : undefined}>
      {badges.length > 0 && (
        <div className="tv-anime-badges" role="group" aria-label="On AniList">
          {badges.map((b, i) => (
            <span key={b} className="tv-anime-badge" data-tone={i === 0 && anime.popularity ? undefined : "rank"}>
              {b}
            </span>
          ))}
        </div>
      )}
      {anime.tags.length > 0 &&
        (compact ? (
          <div className="tv-dots tv-anime-tagline" role="group" aria-label="Tags">
            <div className="tv-dots-list">
              {anime.tags.map((t) => (
                <span key={t}>{t}</span>
              ))}
            </div>
          </div>
        ) : (
          <div className="tv-anime-tags" role="group" aria-label="Tags">
            {anime.tags.map((t) => (
              <span key={t} className="tv-anime-tag">{t}</span>
            ))}
          </div>
        ))}
    </div>
  );
}

/* ── Next episode with AniList's exact time ───────────────────────────── */

const whenFormat = new Intl.DateTimeFormat(undefined, { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const laterFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });

/** Seconds since the epoch, refreshed every minute while mounted. */
function useNowSeconds(): number {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now() / 1000), 60_000);
    return () => window.clearInterval(t);
  }, []);
  return now;
}

/**
 * A countdown to the next episode. Also used for other shows, with TVmaze's
 * time (`source` credits it).
 */
export function AnimeNextEpisode({
  view,
  fallback = null,
  source,
}: {
  view: NextEpisodeView;
  fallback?: ReactNode;
  source?: { label: string; url: string };
}) {
  const now = useNowSeconds();
  // The page can stay open past an airing: move on to the next scheduled one,
  // and back to TMDB's block when none is left.
  const [cur, ...rest] = pendingAirings(view, now);
  if (!cur) return <>{fallback}</>;
  return (
    <div className="tv-next">
      <span className="tv-next-label">Next episode</span>
      <span className="tv-next-title">
        {cur.label}
        {cur.name ? ` — ${cur.name}` : ""}
      </span>
      <span className="tv-next-date">
        {whenFormat.format(new Date(cur.airingAt * 1000))} · <span className="tv-next-countdown">{formatCountdown(cur.airingAt - now)}</span>
      </span>
      {view.weekly && <span className="tv-next-weekly">New episodes {view.weekly}</span>}
      {source && (
        <a className="tv-next-source" href={source.url} target="_blank" rel="noopener noreferrer">
          Schedule via {source.label}
        </a>
      )}
      {rest.length > 0 && (
        <ul className="tv-next-later" aria-label="Later episodes">
          {rest.map((l) => (
            <li key={l.airingAt}>
              <span>{l.label}</span>
              <span>{laterFormat.format(new Date(l.airingAt * 1000))}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/* ── Characters & voice cast ──────────────────────────────────────────── */

const ROLE_LABEL: Record<AnimeCharacter["role"], string> = { MAIN: "Main", SUPPORTING: "Supporting", BACKGROUND: "Background" };

/**
 * Characters with their voice actors, in the original language or the
 * English dub. A voice actor who is in TMDB's cast for this show opens our
 * person page; anyone else opens their AniList page.
 */
export function AnimeCharacters({
  characters,
  nativeLanguage,
  cast,
  onPerson,
  rowRef,
  controls,
}: {
  characters: AnimeCharacter[];
  nativeLanguage: string;
  cast: TvCastMember[];
  onPerson: (tmdbPersonId: number) => void;
  rowRef: RefObject<HTMLDivElement | null>;
  /** Desktop scroll buttons, shown at the end of the header. */
  controls?: ReactNode;
}) {
  const nativeCount = characters.filter((c) => c.native.length > 0).length;
  const englishCount = characters.filter((c) => c.english.length > 0).length;
  // Original voices first, unless AniList barely lists them for this show.
  const [picked, setPicked] = useState<"native" | "english" | null>(null);
  const hasDub = nativeCount > 0 && englishCount > 0;
  const english = englishCount > 0 && (nativeCount === 0 || (picked ?? (nativeCount * 2 < englishCount ? "english" : "native")) === "english");
  return (
    <section aria-labelledby="tv-characters-title" className="tv-anime-fade">
      <div className="tv-anime-section-head">
        <div className="tv-anime-section-titles">
          <h3 id="tv-characters-title" className="tv-anime-section-title">Characters &amp; voice cast</h3>
          {hasDub && (
            <div className="tv-voice-toggle" role="group" aria-label="Voice language">
              <button type="button" className="tv-pill" aria-pressed={!english} onClick={() => setPicked("native")}>{nativeLanguage}</button>
              <button type="button" className="tv-pill" aria-pressed={english} onClick={() => setPicked("english")}>English</button>
            </div>
          )}
        </div>
        {controls}
      </div>
      <div ref={rowRef} className="tv-hrow" style={{ gap: "14px" }}>
        {characters.map((ch) => {
          const voice = (english ? ch.english : ch.native)[0];
          const member = voice ? matchCastMember(voice.name, cast) : undefined;
          const voiceBody = voice ? (
            <>
              <span className="tv-character-voice-photo">
                {voice.image ? <img src={voice.image} alt="" width={28} height={28} loading="lazy" decoding="async" /> : <span aria-hidden>{voice.name[0]}</span>}
              </span>
              <span className="tv-character-voice-name">{voice.name}</span>
            </>
          ) : null;
          return (
            <div key={ch.id} className="tv-character">
              <span className="tv-character-photo">
                {ch.image ? <img src={ch.image} alt="" width={84} height={112} loading="lazy" decoding="async" /> : <span aria-hidden>{ch.name[0]}</span>}
              </span>
              <span className="tv-character-name">{ch.name}</span>
              <span className="tv-character-role">{ROLE_LABEL[ch.role]}</span>
              {voice && member ? (
                <button type="button" className="tv-character-voice" onClick={() => onPerson(member.id)} aria-label={`${voice.name}, voice of ${ch.name}`}>
                  {voiceBody}
                </button>
              ) : voice ? (
                <a className="tv-character-voice" href={voice.siteUrl} target="_blank" rel="noopener noreferrer" aria-label={`${voice.name}, voice of ${ch.name}, on AniList (opens in a new tab)`}>
                  {voiceBody}
                </a>
              ) : null}
            </div>
          );
        })}
      </div>
    </section>
  );
}

/* ── Related titles / fans also watch ─────────────────────────────────── */

/**
 * A rail of AniList titles. Mapped to TMDB → our show page or movie page;
 * the show being viewed → a plain card ("Part of this show"); otherwise the
 * title's AniList page in a new tab.
 */
export function AnimeRail({
  id,
  title,
  items,
  onShow,
  onMovie,
  rowRef,
  controls,
}: {
  id: string;
  title: string;
  items: AnimeLink[];
  onShow: (seed: ShowSeed) => void;
  onMovie: (movie: DetailMovie) => void;
  rowRef: RefObject<HTMLDivElement | null>;
  controls?: ReactNode;
}) {
  if (items.length === 0) return null;
  return (
    <section aria-labelledby={id} className="tv-anime-fade">
      <div className="tv-anime-section-head">
        <h3 id={id} className="tv-anime-section-title">{title}</h3>
        {controls}
      </div>
      <div ref={rowRef} className="tv-hrow" style={{ gap: "12px" }}>
        {items.map((it) => {
          const ref = it.tmdb;
          const name = ref?.name ?? it.title;
          const poster = ref?.poster_path ? posterUrl(ref.poster_path, "w185") : it.cover;
          const meta = it.self ? "Part of this show" : [it.relation, formatLabel(it.format), it.year].filter(Boolean).join(" · ");
          const body = (
            <>
              <span className="tv-similar-poster">{poster && <img src={poster} alt="" width={185} height={278} loading="lazy" decoding="async" />}</span>
              <span className="tv-similar-name">{name}</span>
              {meta && <span className="tv-rail-label">{meta}</span>}
            </>
          );
          if (it.self) {
            return <div key={it.anilistId} className="tv-similar is-static">{body}</div>;
          }
          if (ref?.kind === "tv") {
            return (
              <button key={it.anilistId} type="button" className="tv-similar" onClick={() => onShow({ id: ref.id, name: ref.name, poster_path: ref.poster_path, year: ref.year })}>
                {body}
              </button>
            );
          }
          if (ref?.kind === "movie") {
            return (
              <button
                key={it.anilistId}
                type="button"
                className="tv-similar"
                onClick={() =>
                  onMovie({ id: ref.id, tmdb_id: ref.id, title: ref.name, poster_path: ref.poster_path ?? undefined, year: ref.year ?? undefined, overview: ref.overview ?? undefined })
                }
              >
                {body}
              </button>
            );
          }
          return (
            <a key={it.anilistId} className="tv-similar" href={it.siteUrl} target="_blank" rel="noopener noreferrer" aria-label={`${name} on AniList (opens in a new tab)`}>
              {body}
            </a>
          );
        })}
      </div>
    </section>
  );
}
