"use client";

import { useEffect, useRef, useState } from "react";

import { posterUrl } from "@/lib/api";
import { useAward } from "@/lib/awards";
import { formatMoney, type FilmExtras, type FilmSeriesEntry } from "@/lib/film-extras-core";
import { AwardPill, ScoreRow, type ScoreProps } from "@/design-system/components/Score";

/**
 * Movie-sheet pieces from /api/film/extras (lib/film-extras-core.ts). Each
 * renders nothing when it has nothing to show, so a film Wikidata or MDBList
 * barely knows looks exactly like it did before. All of it is display-only.
 */

const sectionLabel: React.CSSProperties = {
  margin: 0,
  fontSize: "10px",
  fontWeight: 700,
  letterSpacing: "0.08em",
  textTransform: "uppercase",
  color: "rgba(255, 255, 255, 0.45)",
};

/* ── Ratings row ──────────────────────────────────────────────────────── */

/**
 * IMDb (ours, there from the first frame) → Rotten Tomatoes → Letterboxd
 * (MDBList, land a moment later to its right). Each links to its page.
 */
export function FilmScores({
  imdb,
  imdbId,
  imdbVotes,
  extras,
}: {
  imdb: string | null;
  imdbId?: string | null;
  imdbVotes?: number | null;
  extras: FilmExtras | null;
}) {
  const scores: ScoreProps[] = [];
  if (imdb) {
    scores.push({
      source: "imdb",
      value: imdb,
      href: imdbId && /^tt\d+$/.test(imdbId) ? `https://www.imdb.com/title/${imdbId}/` : null,
      detail: imdbVotes ? `${compact(imdbVotes)} ratings` : undefined,
    });
  }
  for (const s of extras?.scores ?? []) {
    scores.push({
      source: s.source,
      value: s.value,
      fresh: s.fresh,
      href: s.url,
      detail: s.votes ? `${compact(s.votes)} ${s.source === "tomatoes" ? "reviews" : "ratings"}` : undefined,
    });
  }
  return <ScoreRow scores={scores} size="lg" />;
}

function compact(n: number): string {
  return new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 }).format(n);
}

/* ── About this film (Wikipedia) ──────────────────────────────────────── */

/**
 * Flat, no box. `scroll` (desktop): long leads scroll inside a fixed height
 * with a fade at the bottom edge until the end is reached. Otherwise
 * (phones): five lines and "Read more".
 */
export function FilmAbout({
  extras,
  scroll = false,
  maxHeight = null,
  sectionRef,
}: {
  extras: FilmExtras | null;
  scroll?: boolean;
  /** Desktop: the text's height from the sheet's layout (null = 9 lines). */
  maxHeight?: number | null;
  sectionRef?: React.Ref<HTMLElement>;
}) {
  const [open, setOpen] = useState(false);
  const [atEnd, setAtEnd] = useState(false);
  const textRef = useRef<HTMLParagraphElement>(null);
  const about = extras?.about;

  useEffect(() => {
    const el = textRef.current;
    if (!scroll || !el) return;
    const check = () => setAtEnd(el.scrollTop + el.clientHeight >= el.scrollHeight - 2);
    check();
    el.addEventListener("scroll", check, { passive: true });
    // The height animates when the layout gives About more room: re-check
    // as it grows, so the fade goes once the whole text shows.
    const ro = new ResizeObserver(check);
    ro.observe(el);
    return () => {
      el.removeEventListener("scroll", check);
      ro.disconnect();
    };
  }, [scroll, about, maxHeight]);

  if (!about) return null;
  const long = about.extract.length > 420;
  return (
    <section
      ref={sectionRef}
      className="film-x-about"
      aria-label="About this film"
      data-scroll={scroll ? "" : undefined}
      data-end={atEnd ? "" : undefined}
      style={maxHeight != null ? ({ "--about-max": `${maxHeight}px` } as React.CSSProperties) : undefined}
    >
      <h4 style={sectionLabel}>About this film</h4>
      <p
        ref={textRef}
        className="film-x-about-text"
        data-clamped={!scroll && long && !open ? "" : undefined}
        tabIndex={scroll ? 0 : undefined}
      >
        {about.extract}
      </p>
      <div className="film-x-about-foot">
        {!scroll && long && (
          <button type="button" className="film-x-link-btn" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
            {open ? "Show less" : "Read more"}
          </button>
        )}
        <a href={about.url} target="_blank" rel="noopener noreferrer" className="film-x-attrib">
          From Wikipedia · CC BY-SA
        </a>
      </div>
    </section>
  );
}

/* ── Release, money, awards ───────────────────────────────────────────── */

const dayFormat = new Intl.DateTimeFormat(undefined, { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
const formatDay = (iso: string) => dayFormat.format(new Date(`${iso}T00:00:00Z`));

/**
 * Release/money facts and awards. `only` renders one of the two (the
 * desktop sheet places them separately, see useBalancedSheet); `slot` is
 * the desktop column it sits in (L poster, M middle, R right), which sets
 * its grid. Phones render both, unslotted.
 */
export function FilmFacts({ extras, only, slot }: { extras: FilmExtras | null; only?: "facts" | "awards"; slot?: "L" | "M" | "R" }) {
  if (!extras) return null;
  const { awards, boxOffice, budget, release } = extras;
  const today = new Date().toISOString().slice(0, 10);
  const facts = only === "awards" ? [] : [
    ...(release?.theatrical ? [{ label: release.theatrical > today ? "In theatres" : "Released", value: formatDay(release.theatrical) }] : []),
    ...(release?.digital ? [{ label: release.digital > today ? "Digital from" : "Digital", value: formatDay(release.digital) }] : []),
    ...(budget ? [{ label: "Budget", value: formatMoney(budget) }] : []),
    ...(boxOffice ? [{ label: "Box office", value: formatMoney(boxOffice) }] : []),
  ];
  const groups = only === "facts" ? [] : awards?.groups ?? [];
  if (groups.length === 0 && facts.length === 0) return null;
  return (
    <div className="film-x-facts" data-slot={slot}>
      {facts.length > 0 && (
        <div className="film-x-money">
          {facts.map((m) => (
            <div key={m.label}>
              <div style={{ ...sectionLabel, marginBottom: "3px" }}>{m.label}</div>
              <div className="film-x-money-value">{m.value}</div>
            </div>
          ))}
        </div>
      )}
      {groups.length > 0 && (
        <div className="film-x-awards">
          <h4 style={sectionLabel}>Awards</h4>
          <ul>
            {groups.map((g) => (
              <li key={g.family}>
                <span className="film-x-award-family">
                  {g.family}
                  {g.wins.length > 1 ? ` ×${g.wins.length}` : ""}
                </span>
                <span className="film-x-award-wins">{g.wins.join(" · ")}</span>
              </li>
            ))}
          </ul>
          {awards && awards.otherCount > 0 && only !== "facts" && (
            <span className="film-x-award-more">
              +{awards.otherCount} other award{awards.otherCount === 1 ? "" : "s"}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

/* ── Series in order ──────────────────────────────────────────────────── */

function SeriesPoster({ entry, index }: { entry: FilmSeriesEntry; index: number }) {
  const award = useAward(entry.tmdbId);
  return (
    <div className="film-x-series-poster">
      {entry.poster_path ? <img src={posterUrl(entry.poster_path, "w185")} alt="" loading="lazy" /> : <span>{entry.title}</span>}
      {award && <AwardPill award={award.award} year={award.year} />}
      <span className="film-x-series-num">{index + 1}</span>
    </div>
  );
}

export function FilmSeries({
  extras,
  onSelect,
}: {
  extras: FilmExtras | null;
  onSelect?: (entry: FilmSeriesEntry) => void;
}) {
  const series = extras?.series;
  const listRef = useRef<HTMLOListElement>(null);
  // Long series: start the rail with this film in view (no smooth scroll,
  // no page scroll — only the rail's own offset).
  useEffect(() => {
    const list = listRef.current;
    const cur = list?.querySelector<HTMLElement>("li[data-current]");
    if (!list || !cur) return;
    const left = cur.offsetLeft - list.offsetLeft;
    if (left + cur.offsetWidth > list.clientWidth) list.scrollLeft = left - (list.clientWidth - cur.offsetWidth) / 2;
  }, [series]);
  if (!series || series.entries.length < 2) return null;
  return (
    <section aria-label={`${series.name}, in order`}>
      <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "12px", marginBottom: "12px" }}>
        <h4 style={{ ...sectionLabel, fontSize: "11px", color: "rgba(255, 255, 255, 0.5)" }}>{series.name}</h4>
        <span className="film-x-series-meta">{series.order === "series" ? "In series order" : "In release order"}</span>
      </div>
      <ol className="film-x-series" ref={listRef}>
        {series.entries.map((e, i) => {
          const card = (
            <>
              <SeriesPoster entry={e} index={i} />
              <span className="film-x-series-title">{e.title}</span>
              {e.year && <span className="film-x-series-year">{e.year}</span>}
            </>
          );
          return (
            <li key={e.tmdbId ?? `${e.title}-${i}`} data-current={e.current ? "" : undefined} aria-current={e.current ? "true" : undefined}>
              {e.current || !onSelect || !e.tmdbId ? (
                <div className="film-x-series-card">{card}</div>
              ) : (
                <button type="button" className="film-x-series-card" onClick={() => onSelect(e)} aria-label={`${e.title}${e.year ? ` (${e.year})` : ""}, film ${i + 1}`}>
                  {card}
                </button>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
