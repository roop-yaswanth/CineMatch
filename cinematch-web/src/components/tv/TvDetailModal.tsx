"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "framer-motion";

import { apiImdbTitle, languageLabel, posterUrl, titleLogoUrl, type ImdbTitle } from "@/lib/api";
import { pushBackHandler } from "@/lib/backStack";
import { pauseHeroTrailers } from "@/lib/heroTrailerHold";
import {
  fetchAnimeShow,
  fetchTvmazeNext,
  fetchTvSeason,
  fetchTvShow,
  tmdbTvUrl,
  type ShowSeed,
  type TvEpisode,
  type TvSeasonDetails,
  type TvShowDetails,
} from "@/lib/tv";
import WatchProvidersPanel, { REGION_TO_COUNTRY, fetchWatchProviders } from "@/components/WatchProvidersPanel";
import Reveal from "@/components/ui/Reveal";
import { TrailerOverlay, defaultTrailer, type DetailMovie } from "@/components/modals/MovieDetailModal";
import type { TrailerVideo } from "@/app/api/tmdb-trailer/route";
import { PersonDetailOverlay } from "@/components/modals/PersonDetailOverlay";
import { tvmazeNextView, type TvmazeNext } from "@/lib/tvmaze-core";
import { ScoreRow } from "@/design-system/components/Score";
import { animeFacts, choiceEpisodes, fansAlsoWatch, looksLikeAnime, matchEpisodeLinks, pickerSeasonCount, reconcileNext, seasonChoices, type AnimeShowData } from "@/lib/anilist-core";
import { AnimeBadges, AnimeCharacters, AnimeRail } from "@/components/tv/AnimeBits";
import { NextEpisodeCard, ScheduledNextEpisode } from "@/components/tv/NextEpisode";

/** Episodes shown before "Show all": long anime seasons run past 100. */
const EPISODE_PAGE = 24;

interface Props {
  seed: ShowSeed | null;
  onClose: () => void;
  /** A recommended show was picked: show it in this same page. */
  onSelectShow: (seed: ShowSeed) => void;
  /** A film was picked from a cast member's credits. */
  onSelectMovie: (movie: DetailMovie) => void;
  userRegion?: string | null;
  /** Above whatever opened it, including the person overlay (1100). */
  zIndex?: number;
}

type TrailerLang = { lang: string; label: string; key: string };

/* ── Small helpers ─────────────────────────────────────────────────────── */

/** "2011-04-17" → local date (not UTC, which can shift the day). */
function parseDay(d: string | null): Date | null {
  if (!d) return null;
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(d);
  return m ? new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3])) : null;
}

const dayFormat = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", year: "numeric" });
const formatDay = (d: string | null) => {
  const date = parseDay(d);
  return date ? dayFormat.format(date) : null;
};

function startOfToday(): number {
  const t = new Date();
  return new Date(t.getFullYear(), t.getMonth(), t.getDate()).getTime();
}

function isFuture(d: string | null): boolean {
  const date = parseDay(d);
  return !!date && date.getTime() > startOfToday();
}

const formatMinutes = (m: number | null) =>
  !m ? null : m >= 60 ? `${Math.floor(m / 60)}h${m % 60 ? ` ${m % 60}m` : ""}` : `${m}m`;

function yearsLabel(show: TvShowDetails): string | null {
  const from = show.first_air_year;
  if (!from) return null;
  const ongoing = show.in_production || show.status === "Returning Series";
  if (ongoing) return `${from}–`;
  const to = show.last_air_year;
  return to && to !== from ? `${from}–${to}` : String(from);
}

/** Short status words for the chip ("Returning Series" says less than "Ongoing"). */
const STATUS_LABEL: Record<string, string> = {
  "Returning Series": "Ongoing",
  Ended: "Ended",
  Canceled: "Cancelled",
  "In Production": "In production",
  Planned: "Planned",
  Pilot: "Pilot",
};

/** "Season 3 — 13 episodes", or "S1 · East Blue — 61 episodes" for named arcs. */
function seasonOptionLabel(s: { season_number: number; name: string; episode_count: number }): string {
  const eps = `${s.episode_count} episode${s.episode_count === 1 ? "" : "s"}`;
  const generic = s.season_number === 0 || /^season\s+\d+$/i.test(s.name.trim());
  return generic ? `${s.name} — ${eps}` : `S${s.season_number} · ${s.name} — ${eps}`;
}

/** Season 1 first; specials (season 0) last. */
function sortSeasons<T extends { season_number: number }>(s: T[]): T[] {
  return [...s].sort((a, b) => (a.season_number === 0 ? 1 : b.season_number === 0 ? -1 : a.season_number - b.season_number));
}

const sectionTitle: React.CSSProperties = {
  margin: 0,
  fontSize: "11px",
  fontWeight: 700,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  color: "rgba(255, 255, 255, 0.5)",
};

const roundBtn: React.CSSProperties = {
  width: "26px",
  height: "26px",
  borderRadius: "50%",
  border: "1px solid rgba(255,255,255,0.12)",
  background: "rgba(255,255,255,0.06)",
  color: "rgba(255,255,255,0.8)",
  cursor: "pointer",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
};

function ScrollButtons({ target, step, label }: { target: React.RefObject<HTMLDivElement | null>; step: number; label: string }) {
  return (
    <div style={{ display: "flex", gap: "6px" }}>
      <button type="button" style={roundBtn} aria-label={`Scroll ${label} left`} onClick={() => target.current?.scrollBy({ left: -step, behavior: "smooth" })}>
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden><polyline points="15 18 9 12 15 6" /></svg>
      </button>
      <button type="button" style={roundBtn} aria-label={`Scroll ${label} right`} onClick={() => target.current?.scrollBy({ left: step, behavior: "smooth" })}>
        <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden><polyline points="9 18 15 12 9 6" /></svg>
      </button>
    </div>
  );
}

/* ── Episode row ───────────────────────────────────────────────────────── */

function EpisodeRow({
  ep,
  display,
  link,
  fallbackStill,
}: {
  ep: TvEpisode;
  /** The number to show (AniList's numbering when seasons follow it). */
  display: number;
  /** The episode's page on an official streaming service, when verified. */
  link?: { url: string; site: string };
  fallbackStill: string | null;
}) {
  const [open, setOpen] = useState(false);
  // "More" only when the clamped overview really is cut off.
  const [clamped, setClamped] = useState(false);
  const overviewRef = useCallback((el: HTMLParagraphElement | null) => {
    if (!el) return;
    const ro = new ResizeObserver(() => {
      if (!el.classList.contains("is-open")) setClamped(el.scrollHeight > el.clientHeight + 1);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const upcoming = isFuture(ep.air_date) || !ep.air_date;
  const date = formatDay(ep.air_date);
  const length = formatMinutes(ep.runtime);
  const still = ep.still_path ? posterUrl(ep.still_path, "w300") : fallbackStill;

  const meta = [upcoming ? (date ? `Airs ${date}` : "Air date TBA") : date, upcoming ? null : length].filter(Boolean).join(" · ");

  return (
    <li className={`tv-episode${upcoming ? " is-upcoming" : ""}`}>
      <div className="tv-episode-still">
        {still ? (
          <img src={still} alt="" width={300} height={169} loading="lazy" decoding="async" style={!ep.still_path ? { filter: "blur(6px) brightness(0.55)", transform: "scale(1.1)" } : undefined} />
        ) : null}
        <span className="tv-episode-num" aria-hidden>{display}</span>
      </div>
      <div className="tv-episode-body">
        <div className="tv-episode-head">
          <span className="tv-episode-title">
            <span className="tv-episode-index">{display}.</span>{" "}
            {link ? (
              <a
                className="tv-ep-link"
                href={link.url}
                target="_blank"
                rel="noopener noreferrer"
                aria-label={`Watch episode ${display}, ${ep.name}, on ${link.site} (opens in a new tab)`}
              >
                {ep.name}
              </a>
            ) : (
              ep.name
            )}
          </span>
          {link && (
            <span className="tv-ep-site" aria-hidden>
              ▶ {link.site}
            </span>
          )}
          {ep.marker && (
            <span className="tv-episode-badge">{ep.marker === "finale" ? "Finale" : "Mid-season finale"}</span>
          )}
        </div>
        {meta && <div className="tv-episode-meta">{meta}</div>}
        {ep.overview && (
          <p ref={overviewRef} className={`tv-episode-overview${open ? " is-open" : ""}`}>
            {ep.overview}
          </p>
        )}
        {ep.overview && (clamped || open) && (
          <button type="button" className="tv-episode-more" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
            {open ? "Less" : "More"}
          </button>
        )}
      </div>
    </li>
  );
}

/* ── Modal ─────────────────────────────────────────────────────────────── */

/**
 * In-app show page: series, anime and cartoons with seasons and episodes,
 * cast, trailer, where to watch and similar shows. Opened through
 * `openShow()` (lib/tv) when "Open shows in CineMatch" is on.
 *
 * Shows can't be rated or watchlisted yet: the backend's history and
 * recommendation actions are keyed by movie id, and TMDB reuses the same
 * numbers for shows, so a rating here would land on an unrelated film.
 */
export default function TvDetailModal({ seed, onClose, onSelectShow, onSelectMovie, userRegion, zIndex = 1200 }: Props) {
  const isOpen = !!seed;
  const id = seed?.id ?? 0;

  const [isMobile, setIsMobile] = useState(false);
  const [details, setDetails] = useState<{ forId: number; data: TvShowDetails | null } | null>(null);
  const [reloadKey, setReloadKey] = useState(0);
  // The picked season choice; its TMDB season is the fallback when AniList
  // data lands later and the choices change under it.
  const [seasonPick, setSeasonPick] = useState<{ forId: number; key: string; tmdbSeason: number } | null>(null);
  const [seasonResult, setSeasonResult] = useState<{ key: string; data: TvSeasonDetails | null } | null>(null);
  const [seasonRetry, setSeasonRetry] = useState(0);
  const [showAllFor, setShowAllFor] = useState<string | null>(null);
  const [imdb, setImdb] = useState<{ forId: string; data: ImdbTitle | null } | null>(null);
  // Keyed by show: picking another show (from a cast member's credits or
  // "More like this") swaps the page, so per-show panels start closed.
  const [watchFor, setWatchFor] = useState<number | null>(null);
  const [person, setPerson] = useState<{ forId: number; personId: number } | null>(null);
  const [trailer, setTrailer] = useState<{ forId: number; loading: boolean; languages: TrailerLang[]; videos: TrailerVideo[]; key: string | null } | null>(null);
  const [playerKey, setPlayerKey] = useState<string | null>(null);
  // AniList details for anime (null: not anime, no match or unavailable).
  const [anime, setAnime] = useState<{ forId: number; data: AnimeShowData | null } | null>(null);
  const [animeAt, setAnimeAt] = useState(() => Date.now() / 1000);
  const [tvmaze, setTvmaze] = useState<{ forId: number; data: TvmazeNext | null; at: number } | null>(null);

  const scrollRef = useRef<HTMLDivElement>(null);
  const castRowRef = useRef<HTMLDivElement>(null);
  const similarRowRef = useRef<HTMLDivElement>(null);
  const charactersRowRef = useRef<HTMLDivElement>(null);
  const relatedRowRef = useRef<HTMLDivElement>(null);
  const fansRowRef = useRef<HTMLDivElement>(null);

  const showWatch = watchFor === id;
  const setShowWatch = (fn: (v: boolean) => boolean) => setWatchFor(fn(showWatch) ? id : null);
  const activePersonId = person?.forId === id ? person.personId : null;
  const setActivePersonId = (personId: number | null) => setPerson(personId == null ? null : { forId: id, personId });

  useEffect(() => {
    const check = () => setIsMobile(window.innerWidth < 900);
    check();
    window.addEventListener("resize", check);
    return () => window.removeEventListener("resize", check);
  }, []);

  // Lock page scroll while open, restoring whatever an underlying modal set.
  useEffect(() => {
    if (!isOpen) return;
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = prev;
    };
  }, [isOpen]);

  // Back gesture / Escape close it (Escape is left to the trailer or person
  // view while one of those is on top).
  const onCloseRef = useRef(onClose);
  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);
  useEffect(() => {
    if (!isOpen) return;
    return pushBackHandler(() => onCloseRef.current());
  }, [isOpen]);
  // The dashboard hero's trailer stops while this page covers it.
  useEffect(() => (isOpen ? pauseHeroTrailers() : undefined), [isOpen]);
  const layeredRef = useRef(false);
  useEffect(() => {
    layeredRef.current = !!playerKey || activePersonId != null;
  }, [playerKey, activePersonId]);

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !layeredRef.current) onCloseRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isOpen]);

  // A new show (e.g. picked from "More like this") starts at the top.
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: 0 });
  }, [id]);

  // Show details.
  useEffect(() => {
    if (!id) return;
    let cancelled = false;
    fetchTvShow(id)
      .then((data) => {
        if (!cancelled) setDetails({ forId: id, data });
      })
      .catch(() => {
        if (!cancelled) setDetails({ forId: id, data: null });
      });
    fetchWatchProviders(id, "tv").catch(() => { });
    return () => {
      cancelled = true;
    };
  }, [id, reloadKey]);

  const show = details?.forId === id ? details.data : null;
  const detailsLoading = !details || details.forId !== id;
  const detailsFailed = !detailsLoading && !show;

  // Live IMDb rating (TMDB scores are never shown as quality).
  const imdbId = show?.imdb_id ?? null;
  useEffect(() => {
    if (!imdbId) return;
    let cancelled = false;
    apiImdbTitle({ imdbId })
      .then((data) => {
        if (!cancelled) setImdb({ forId: imdbId, data });
      })
      .catch(() => { });
    return () => {
      cancelled = true;
    };
  }, [imdbId]);
  const imdbRating = imdb && imdb.forId === imdbId ? imdb.data?.rating ?? null : null;

  // AniList, for anime only. Fetched beside TMDB, never waited for: the
  // page is complete without it and gains the anime sections when it lands.
  const isAnime = !!show && looksLikeAnime(show);
  useEffect(() => {
    if (!show || !isAnime) return;
    let cancelled = false;
    fetchAnimeShow(show.id).then((data) => {
      if (cancelled) return;
      setAnime({ forId: show.id, data });
      setAnimeAt(Date.now() / 1000);
    });
    return () => {
      cancelled = true;
    };
  }, [show, isAnime]);
  const animeData = anime?.forId === id && show?.id === id ? anime.data : null;

  // TVmaze's exact air time, for shows that aren't anime (anime get
  // AniList's). Only when TMDB says the show is still running; never waited for.
  const wantsTvmaze = !!show && !isAnime && (show.in_production || !!show.next_episode) && !!(show.imdb_id || show.tvdb_id);
  useEffect(() => {
    if (!show || !wantsTvmaze) return;
    let cancelled = false;
    fetchTvmazeNext(show).then((data) => {
      if (!cancelled) setTvmaze({ forId: show.id, data, at: Date.now() / 1000 });
    });
    return () => {
      cancelled = true;
    };
  }, [show, wantsTvmaze]);
  const tvmazeData = tvmaze?.forId === id && show?.id === id ? tvmaze : null;
  // Latest AniList trailer for the trailer fetch's callback (AniList can land after the click).
  const animeTrailerRef = useRef<string | null>(null);
  useEffect(() => {
    animeTrailerRef.current = animeData?.trailerYoutubeId ?? null;
  }, [animeData]);

  // Seasons: the first regular season unless the user picked another.
  const seasons = useMemo(() => (show ? sortSeasons(show.seasons) : []), [show]);
  // Season picker entries: AniList's seasons when they line up with TMDB's.
  const choices = useMemo(() => (show ? seasonChoices(show.seasons, animeData, seasonOptionLabel) : []), [show, animeData]);
  const picked = seasonPick?.forId === id ? seasonPick : null;
  const choice =
    (picked && (choices.find((c) => c.key === picked.key) ?? choices.find((c) => c.tmdbSeason === picked.tmdbSeason))) ||
    choices.find((c) => c.tmdbSeason > 0) ||
    choices[0] ||
    null;
  const season = choice?.tmdbSeason ?? null;
  // Episodes load per TMDB season, so AniList seasons inside one TMDB season share a fetch.
  const seasonKey = season == null ? null : `${id}:${season}`;

  useEffect(() => {
    if (!show || season == null || !seasonKey) return;
    let cancelled = false;
    fetchTvSeason(show.id, season)
      .then((data) => {
        if (!cancelled) setSeasonResult({ key: seasonKey, data });
      })
      .catch(() => {
        if (!cancelled) setSeasonResult({ key: seasonKey, data: null });
      });
    return () => {
      cancelled = true;
    };
  }, [show, season, seasonKey, seasonRetry]);

  const seasonData = seasonResult?.key === seasonKey ? seasonResult.data : null;
  const seasonLoading = !!seasonKey && seasonResult?.key !== seasonKey;
  const seasonFailed = !!seasonKey && !seasonLoading && !seasonData;
  const episodes = useMemo(() => seasonData?.episodes ?? [], [seasonData]);
  const rows = useMemo(() => (choice ? choiceEpisodes(choice, episodes) : []), [choice, episodes]);
  const links = useMemo(() => (animeData ? matchEpisodeLinks(rows, animeData.chain) : new Map<number, { url: string; site: string }>()), [rows, animeData]);

  // Trailer, on request (an explicit click, so no autoplay consent needed).
  const trailerHere = trailer?.forId === id ? trailer : null;
  // TMDB's trailer first; AniList's YouTube trailer when TMDB has none.
  const trailerKey = trailerHere?.key ?? animeData?.trailerYoutubeId ?? null;
  const watchTrailer = (langKey?: string) => {
    if (langKey) {
      setPlayerKey(langKey);
      return;
    }
    if (trailerHere && !trailerHere.loading) {
      if (trailerKey) setPlayerKey(trailerKey);
      return;
    }
    setTrailer({ forId: id, loading: true, languages: [], videos: [], key: null });
    fetch(`/api/tmdb-trailer?id=${id}&kind=tv`)
      .then((r) => r.json())
      .then((d: { key: string | null; languages?: TrailerLang[]; videos?: TrailerVideo[] }) => {
        const languages = d.languages ?? [];
        const preferred = defaultTrailer(languages, d.videos ?? [], show?.original_language, d.key);
        const tmdbKey = preferred?.key ?? d.key ?? null;
        setTrailer({ forId: id, loading: false, languages, videos: d.videos ?? [], key: tmdbKey });
        const key = tmdbKey ?? animeTrailerRef.current;
        if (key && languages.length <= 1) setPlayerKey(key);
      })
      .catch(() => {
        setTrailer({ forId: id, loading: false, languages: [], videos: [], key: null });
        if (animeTrailerRef.current) setPlayerKey(animeTrailerRef.current);
      });
  };

  if (typeof document === "undefined") return null;

  /* ── Derived view data ── */
  const name = show?.name ?? seed?.name ?? "";
  const posterPath = show?.poster_path ?? seed?.poster_path ?? null;
  const backdropPath = show?.backdrop_path ?? seed?.backdrop_path ?? null;
  const poster = posterPath ? posterUrl(posterPath, "w780") : null;
  const bgImage = backdropPath ? posterUrl(backdropPath, "w1280") : poster;
  const fallbackStill = backdropPath ? posterUrl(backdropPath, "w300") : null;
  const country = userRegion ? (REGION_TO_COUNTRY[userRegion] ?? "US") : "US";

  const metaBits: React.ReactNode[] = [];
  if (show) {
    const years = yearsLabel(show);
    if (years) metaBits.push(<span key="y">{years}</span>);
    if (show.original_language) metaBits.push(<span key="l">{languageLabel(show.original_language)}</span>);
    // The picker's own count when it follows AniList's split, so the two never disagree.
    const seasonCount = pickerSeasonCount(choices) ?? show.number_of_seasons;
    if (seasonCount > 0) {
      metaBits.push(<span key="s">{seasonCount} {seasonCount === 1 ? "season" : "seasons"}</span>);
    }
    const len = formatMinutes(show.episode_runtime);
    if (len) metaBits.push(<span key="r">{len} per episode</span>);
    if (animeData?.score != null) {
      metaBits.push(
        <span key="a" title="AniList users' average score">AniList {animeData.score}%</span>
      );
    }
  } else if (seed?.year) {
    metaBits.push(<span key="y">{seed.year}</span>);
  }

  // "•" only between items on the same line (see .tv-dots in globals.css).
  const metaLine = (
    <div className="tv-dots" style={{ color: "rgba(255,255,255,0.7)", fontSize: "13.5px", fontWeight: 500 }}>
      <div className="tv-dots-list">
        {show?.certification && (
          <span data-glue="">
            <span style={{ padding: "1px 6px", borderRadius: "4px", border: "1px solid rgba(255,255,255,0.25)", fontSize: "11px", fontWeight: 600, color: "rgba(255,255,255,0.85)" }}>
              {show.certification}
            </span>
          </span>
        )}
        {metaBits}
      </div>
    </div>
  );

  const statusChip = show?.status ? (
    <span className="tv-status-chip" data-tone={show.status === "Returning Series" || show.status === "In Production" ? "live" : "done"}>
      {show.type === "Miniseries" && show.status === "Ended" ? "Limited series" : STATUS_LABEL[show.status] ?? show.status}
    </span>
  ) : null;

  const titleBlock = (
    <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
        <span className="tv-kind-chip">TV</span>
        {statusChip}
      </div>
      {show?.logo_path ? (
        <img
          src={titleLogoUrl(show.logo_path, "w500")}
          alt={name}
          style={{ maxHeight: isMobile ? "52px" : "68px", maxWidth: isMobile ? "220px" : "320px", width: "auto", height: "auto", objectFit: "contain", objectPosition: "left", filter: "drop-shadow(0 2px 8px rgba(0,0,0,0.6))", margin: "2px 0 2px" }}
        />
      ) : (
        <h2 id="tv-modal-title" style={{ margin: 0, fontSize: isMobile ? "clamp(22px, 5.5vw, 26px)" : "32px", fontWeight: 700, letterSpacing: "-0.02em", lineHeight: 1.15 }}>
          {name}
        </h2>
      )}
      {show?.original_name && <div style={{ fontSize: "12.5px", color: "rgba(255,255,255,0.5)" }}>{show.original_name}</div>}
    </div>
  );

  // Genres, then the ratings row (IMDb, same system as the movie sheet).
  const genresRow = show && (show.genres.length > 0 || imdbRating != null) ? (
    <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
      {show.genres.length > 0 && (
        <div style={{ display: "flex", gap: "6px", flexWrap: "wrap" }}>
          {show.genres.map((g) => (
            <span key={g} style={{ padding: isMobile ? "3px 11px" : "4px 12px", borderRadius: "999px", background: "rgba(255,255,255,0.08)", border: "1px solid rgba(255,255,255,0.12)", fontSize: "12px", fontWeight: 500, color: "rgba(255,255,255,0.85)" }}>
              {g}
            </span>
          ))}
        </div>
      )}
      {imdbRating != null && (
        <ScoreRow
          size="lg"
          scores={[{ source: "imdb", value: imdbRating.toFixed(1), href: imdbId ? `https://www.imdb.com/title/${imdbId}/` : null }]}
        />
      )}
    </div>
  ) : null;

  // Above existing content, so it slides in instead of jumping the page.
  const animeHeader = (
    <Reveal open={!!animeData}>
      {animeData && <AnimeBadges anime={animeData} compact={isMobile} />}
    </Reveal>
  );

  /* Trailer button */
  const trailerNotFound = trailerHere && !trailerHere.loading && !trailerKey;
  const trailerNode = trailerHere?.loading ? (
    <div className="tv-trailer-btn is-busy" role="status">
      <span className="tv-spinner" aria-hidden />
      Finding trailer…
    </div>
  ) : trailerNotFound ? (
    <div className="tv-trailer-btn is-empty">No trailer available</div>
  ) : (
    <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <button type="button" className="tv-trailer-btn" onClick={() => watchTrailer()}>
        <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden><polygon points="5 3 19 12 5 21 5 3" /></svg>
        Watch trailer
      </button>
      {trailerHere && trailerHere.languages.length > 1 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }} role="group" aria-label="Trailer language">
          {trailerHere.languages.map((tl) => (
            <button
              key={tl.lang}
              type="button"
              className="tv-pill"
              aria-pressed={(trailerHere.videos.find((v) => v.key === playerKey)?.lang ?? null) === tl.lang}
              onClick={() => watchTrailer(tl.key)}
            >
              {tl.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );

  const whereButton = (
    <button type="button" className={`tv-where-btn${showWatch ? " is-open" : ""}`} onClick={() => setShowWatch((v) => !v)} aria-expanded={showWatch}>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
        <rect width="20" height="14" x="2" y="3" rx="3" /><path d="M8 21h8" /><path d="M12 17v4" />
      </svg>
      {showWatch ? "Hide where to watch" : "Where to watch"}
    </button>
  );

  const wherePanel = (
    <Reveal open={showWatch && !!show}>
      {show && <WatchProvidersPanel tmdbId={show.id} kind="tv" defaultCountry={country} movieTitle={show.name} officialLinks={animeData?.services} />}
    </Reveal>
  );

  const overviewNode = show ? (
    <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      {show.tagline && <p style={{ margin: 0, fontSize: "13px", fontStyle: "italic", color: "rgba(255,255,255,0.6)" }}>{show.tagline}</p>}
      <p style={{ margin: 0, fontSize: "13px", lineHeight: 1.6, color: "rgba(255,255,255,0.78)" }}>
        {show.overview || "No overview available."}
      </p>
    </div>
  ) : null;

  const facts = animeData ? animeFacts(animeData) : [];
  const creditsRow = show && (show.created_by.length > 0 || show.networks.length > 0 || facts.length > 0) ? (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "16px 32px", fontSize: "13px" }}>
      {show.created_by.length > 0 && (
        <div>
          <div style={{ ...sectionTitle, fontSize: "10px", marginBottom: "3px", color: "rgba(255,255,255,0.45)" }}>Created by</div>
          <div style={{ fontWeight: 600 }}>
            {show.created_by.map((c, i) => (
              <span key={c.id}>
                <button type="button" className="tv-link-btn" onClick={() => setActivePersonId(c.id)}>{c.name}</button>
                {i < show.created_by.length - 1 ? ", " : ""}
              </span>
            ))}
          </div>
        </div>
      )}
      {show.networks.length > 0 && (
        <div>
          <div style={{ ...sectionTitle, fontSize: "10px", marginBottom: "3px", color: "rgba(255,255,255,0.45)" }}>
            {show.networks.length > 1 ? "Networks" : "Network"}
          </div>
          <div style={{ fontWeight: 600 }}>{show.networks.map((n) => n.name).join(", ")}</div>
        </div>
      )}
      {facts.map((f) => (
        <div key={f.label}>
          <div style={{ ...sectionTitle, fontSize: "10px", marginBottom: "3px", color: "rgba(255,255,255,0.45)" }}>{f.label}</div>
          <div style={{ fontWeight: 600 }}>{f.value}</div>
        </div>
      ))}
    </div>
  ) : null;

  const next = show?.next_episode;
  const nextView = show && animeData ? reconcileNext(show, animeData, choices, animeAt) : null;
  const tmdbNextNode = next ? (
    <NextEpisodeCard label={`S${next.season_number} · E${next.episode_number}`} name={next.name} day={parseDay(next.air_date)} />
  ) : null;
  // AniList's timed block; TMDB's again once every scheduled airing has passed.
  const tvmazeView = show && tvmazeData ? tvmazeNextView(tvmazeData.data, show.next_episode, show.last_episode, tvmazeData.at) : null;
  const nextNode = nextView ? (
    <ScheduledNextEpisode view={nextView} fallback={tmdbNextNode} />
  ) : tvmazeView ? (
    <ScheduledNextEpisode view={tvmazeView} fallback={tmdbNextNode} source={tvmazeData?.data?.url ? { label: "TVmaze", url: tvmazeData.data.url } : undefined} />
  ) : (
    tmdbNextNode
  );

  /* Seasons & episodes */
  const choiceKey = choice ? `${id}:${choice.key}` : null;
  const showAll = showAllFor === choiceKey;
  const visibleRows = showAll ? rows : rows.slice(0, EPISODE_PAGE);
  const currentSeason = seasons.find((s) => s.season_number === season) ?? null;
  // TMDB's season overview and year describe the whole TMDB season, so they
  // show only when the choice is that whole season.
  const wholeTmdbSeason = !!choice && !!currentSeason && (choice.absFrom === null || choice.count === currentSeason.episode_count);
  const choiceYear = wholeTmdbSeason ? currentSeason?.air_year : Number(rows[0]?.ep.air_date?.slice(0, 4)) || null;
  const choiceLabel = (c: (typeof choices)[number]) =>
    c.wholeEntry ? `${c.label} — ${c.count} episode${c.count === 1 ? "" : "s"}${c.score != null ? ` · AniList ${c.score}%` : ""}` : c.label;

  const seasonsSection = show && choices.length > 0 ? (
    <section aria-labelledby="tv-seasons-title" style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
      <h3 id="tv-seasons-title" style={sectionTitle}>
        {choices.length > 1 ? "Seasons & episodes" : "Episodes"}
      </h3>

      {choices.length > 1 && (
        <div className="tv-season-select-wrap">
          <label htmlFor="tv-season-select" className="sr-only">Season</label>
          <select
            id="tv-season-select"
            className="tv-season-select"
            value={choice?.key ?? ""}
            onChange={(e) => {
              const next = choices.find((c) => c.key === e.target.value);
              if (next) setSeasonPick({ forId: id, key: next.key, tmdbSeason: next.tmdbSeason });
            }}
          >
            {choices.map((c) => (
              <option key={c.key} value={c.key}>
                {choiceLabel(c)}
              </option>
            ))}
          </select>
          <svg className="tv-season-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </div>
      )}

      {choice && (
        <div className="tv-season-head">
          {[choiceYear, `${choice.count} episode${choice.count === 1 ? "" : "s"}`]
            .filter(Boolean)
            .join(" · ")}
        </div>
      )}
      {wholeTmdbSeason && seasonData?.overview && <p className="tv-season-overview">{seasonData.overview}</p>}

      {seasonLoading && (
        <ul className="tv-episodes" aria-busy="true" aria-label="Loading episodes">
          {Array.from({ length: 4 }).map((_, i) => (
            <li key={i} className="tv-episode">
              <div className="tv-episode-still skeleton-shimmer" />
              <div className="tv-episode-body" style={{ gap: "8px" }}>
                <div className="skeleton-shimmer" style={{ height: 14, width: "55%", borderRadius: 999 }} />
                <div className="skeleton-shimmer" style={{ height: 10, width: "30%", borderRadius: 999 }} />
                <div className="skeleton-shimmer" style={{ height: 10, width: "90%", borderRadius: 999 }} />
              </div>
            </li>
          ))}
        </ul>
      )}

      {seasonFailed && (
        <div className="tv-error" role="alert">
          Couldn&rsquo;t load these episodes.
          <button type="button" className="tv-pill" onClick={() => setSeasonRetry((n) => n + 1)}>Try again</button>
        </div>
      )}

      {!seasonLoading && seasonData && (
        rows.length === 0 ? (
          <p className="tv-season-overview">No episodes listed yet.</p>
        ) : (
          <>
            <ul className="tv-episodes">
              {visibleRows.map((r) => (
                <EpisodeRow key={r.ep.id} ep={r.ep} display={r.display} link={links.get(r.ep.id)} fallbackStill={fallbackStill} />
              ))}
            </ul>
            {!showAll && rows.length > EPISODE_PAGE && (
              <button type="button" className="tv-show-all" onClick={() => setShowAllFor(choiceKey)}>
                Show all {rows.length} episodes
              </button>
            )}
          </>
        )
      )}
    </section>
  ) : null;

  const castSection = show && show.cast.length > 0 ? (
    <section aria-labelledby="tv-cast-title">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "12px" }}>
        <h3 id="tv-cast-title" style={sectionTitle}>Cast</h3>
        {!isMobile && <ScrollButtons target={castRowRef} step={260} label="cast" />}
      </div>
      <div ref={castRowRef} className="tv-hrow" style={{ gap: "16px" }}>
        {show.cast.map((c) => (
          <button key={c.id} type="button" className="tv-cast" onClick={() => setActivePersonId(c.id)}>
            <span className="tv-cast-photo">
              {c.profile_path ? (
                <img src={posterUrl(c.profile_path, "w185")} alt="" width={185} height={278} loading="lazy" />
              ) : (
                <span aria-hidden>{c.name?.[0] ?? "?"}</span>
              )}
            </span>
            <span className="tv-cast-name">{c.name}</span>
            {c.character && <span className="tv-cast-role">{c.character}</span>}
          </button>
        ))}
      </div>
    </section>
  ) : null;

  const similarSection = show && show.similar.length > 0 ? (
    <section aria-labelledby="tv-similar-title">
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "12px" }}>
        <h3 id="tv-similar-title" style={sectionTitle}>More like this</h3>
        {!isMobile && <ScrollButtons target={similarRowRef} step={320} label="similar shows" />}
      </div>
      <div ref={similarRowRef} className="tv-hrow" style={{ gap: "12px" }}>
        {show.similar.map((s) => (
          <button
            key={s.id}
            type="button"
            className="tv-similar"
            onClick={() => onSelectShow({ id: s.id, name: s.name, poster_path: s.poster_path, backdrop_path: s.backdrop_path, year: s.year })}
          >
            <span className="tv-similar-poster">
              {s.poster_path && <img src={posterUrl(s.poster_path, "w185")} alt="" width={185} height={278} loading="lazy" />}
            </span>
            <span className="tv-similar-name">{s.name}</span>
            {s.year && <span className="tv-similar-year">{s.year}</span>}
          </button>
        ))}
      </div>
    </section>
  ) : null;

  /* Anime: characters replace the cast row; related titles and fans' picks
     sit before "More like this" (minus what it already shows). */
  const charactersSection = animeData && show && animeData.characters.length >= 4 ? (
    <AnimeCharacters
      key={animeData.anilistId}
      characters={animeData.characters}
      nativeLanguage={animeData.nativeLanguage}
      cast={show.cast}
      onPerson={setActivePersonId}
      rowRef={charactersRowRef}
      controls={!isMobile && <ScrollButtons target={charactersRowRef} step={260} label="characters" />}
    />
  ) : null;
  const relatedSection = animeData ? (
    <AnimeRail
      id="tv-related-title"
      title="Related"
      items={animeData.related}
      onShow={onSelectShow}
      onMovie={onSelectMovie}
      rowRef={relatedRowRef}
      controls={!isMobile && <ScrollButtons target={relatedRowRef} step={320} label="related titles" />}
    />
  ) : null;
  const fansSection = animeData ? (
    <AnimeRail
      id="tv-fans-title"
      title="Fans also watch"
      items={fansAlsoWatch(animeData.recommendations, show?.similar.map((s) => s.id) ?? [])}
      onShow={onSelectShow}
      onMovie={onSelectMovie}
      rowRef={fansRowRef}
      controls={!isMobile && <ScrollButtons target={fansRowRef} step={320} label="fans' picks" />}
    />
  ) : null;
  const animeCredit = animeData ? (
    <p className="tv-anime-credit tv-anime-fade">
      Anime data from{" "}
      <a href={animeData.siteUrl} target="_blank" rel="noopener noreferrer">AniList</a>
    </p>
  ) : null;

  const loadingBody = (
    <div style={{ display: "flex", flexDirection: "column", gap: "12px" }} aria-busy="true">
      <div className="skeleton-shimmer" style={{ height: 14, width: "40%", borderRadius: 999 }} />
      <div className="skeleton-shimmer" style={{ height: 44, width: "100%", borderRadius: 999 }} />
      <div className="skeleton-shimmer" style={{ height: 10, width: "95%", borderRadius: 999 }} />
      <div className="skeleton-shimmer" style={{ height: 10, width: "88%", borderRadius: 999 }} />
      <div className="skeleton-shimmer" style={{ height: 10, width: "70%", borderRadius: 999 }} />
    </div>
  );

  const failedBody = (
    <div className="tv-error" role="alert">
      Couldn&rsquo;t load this show.
      <button type="button" className="tv-pill" onClick={() => setReloadKey((n) => n + 1)}>Try again</button>
      <a className="tv-pill" href={tmdbTvUrl(id)} target="_blank" rel="noopener noreferrer">Open on TMDB</a>
    </div>
  );

  const posterCard = (width: number | string, radius: number) => (
    <div className="tv-poster" style={{ width, borderRadius: radius }}>
      {poster ? <img src={poster} alt={name} /> : <span className="tv-poster-empty">{name}</span>}
    </div>
  );

  const mainInfo = detailsFailed ? failedBody : detailsLoading ? loadingBody : (
    <>
      {trailerNode}
      {isMobile && whereButton}
      {isMobile && wherePanel}
      {nextNode}
      {overviewNode}
      {creditsRow}
    </>
  );

  return createPortal(
    <AnimatePresence>
      {isOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={name || "TV show"}
          style={{ position: "fixed", inset: 0, zIndex, display: "flex", alignItems: isMobile ? "flex-start" : "center", justifyContent: "center" }}
        >
          <AnimatePresence>
            {playerKey && (
              <TrailerOverlay
                videoKey={playerKey}
                title={name}
                languages={trailerHere?.languages}
                selectedLanguage={playerKey}
                onSelectLanguage={(k) => setPlayerKey(k)}
                onClose={() => setPlayerKey(null)}
                zIndex={zIndex + 100}
                videos={trailerHere?.videos}
              />
            )}
          </AnimatePresence>

          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={(e) => { if (e.target === e.currentTarget) onClose(); }}
            style={{ position: "absolute", inset: 0, background: "rgba(0,0,0,0.75)", backdropFilter: "blur(14px)", WebkitBackdropFilter: "blur(14px)" }}
          />

          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 15 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 15 }}
            transition={{ type: "spring", damping: 26, stiffness: 320 }}
            className="tv-modal"
            data-mobile={isMobile ? "true" : undefined}
          >
            {/* Ambient blurred backdrop */}
            <div aria-hidden className="tv-modal-ambient">
              {bgImage && <img src={bgImage} alt="" />}
              <div />
            </div>

            <button type="button" className="tv-close" onClick={onClose} aria-label="Close">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                <line x1="18" y1="6" x2="6" y2="18" /><line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>

            <div ref={scrollRef} className="tv-modal-scroll">
              {isMobile ? (
                <div className="tv-modal-body">
                  {/* Poster beside title + core facts; chips get the full width below. */}
                  <div className="tv-head-m">
                    <div className="tv-head-m-top">
                      {posterCard("100px", 12)}
                      <div className="tv-head-m-info">
                        {titleBlock}
                        {metaLine}
                      </div>
                    </div>
                    {genresRow}
                    {animeHeader}
                  </div>
                  {mainInfo}
                  {seasonsSection}
                  {charactersSection ?? castSection}
                  {relatedSection}
                  {fansSection}
                  {similarSection}
                  {animeCredit}
                </div>
              ) : (
                <div className="tv-modal-body">
                  <div style={{ display: "flex", gap: "34px", alignItems: "flex-start" }}>
                    <div style={{ flex: "0 0 260px", display: "flex", flexDirection: "column", gap: "12px" }}>
                      {posterCard("100%", 20)}
                      {show && whereButton}
                      {wherePanel}
                    </div>
                    <div style={{ flex: 1, minWidth: 0, display: "flex", flexDirection: "column", gap: "18px" }}>
                      <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                        {titleBlock}
                        {metaLine}
                        {genresRow}
                        {animeHeader}
                      </div>
                      <div style={{ display: "flex", flexDirection: "column", gap: "16px", maxWidth: "620px" }}>
                        {mainInfo}
                      </div>
                    </div>
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: "28px", paddingTop: "10px", borderTop: "1px solid rgba(255,255,255,0.06)" }}>
                    {seasonsSection}
                    {charactersSection ?? castSection}
                    {relatedSection}
                    {fansSection}
                    {similarSection}
                    {animeCredit}
                  </div>
                </div>
              )}
            </div>

            <AnimatePresence>
              {activePersonId != null && (
                <PersonDetailOverlay
                  personId={activePersonId}
                  zIndex={zIndex + 1000}
                  onClose={() => setActivePersonId(null)}
                  onSelectMovie={(m) => {
                    setActivePersonId(null);
                    onSelectMovie(m);
                  }}
                />
              )}
            </AnimatePresence>
          </motion.div>
        </div>
      )}
    </AnimatePresence>,
    document.body
  );
}
