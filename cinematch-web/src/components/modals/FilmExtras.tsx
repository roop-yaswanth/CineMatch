"use client";

import { useEffect, useRef, useState } from "react";

import { posterUrl } from "@/lib/api";
import { formatMoney, type FilmExtras, type FilmSeriesEntry } from "@/lib/film-extras-core";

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

/* ── Score badges (under the meta line) ───────────────────────────────── */

/** Tone of a 0-100 score: a small dot, so the row stays monochrome. */
const tone = (score: number) => (score >= 75 ? "high" : score >= 55 ? "mid" : "low");

export function FilmScoreBadges({ extras, compact = false }: { extras: FilmExtras | null; compact?: boolean }) {
  if (!extras || extras.scores.length === 0) return null;
  return (
    <div className="film-x-scores" data-compact={compact ? "" : undefined} role="group" aria-label="Critic and audience scores">
      {extras.scores.map((s) => {
        const body = (
          <>
            <span className="film-x-score-dot" data-tone={tone(s.score)} aria-hidden />
            <span className="film-x-score-value">{s.value}</span>
            <span className="film-x-score-label">{s.label}</span>
          </>
        );
        const title = s.votes ? `${s.label}: ${s.value} (${s.votes.toLocaleString()} ${s.source === "tomatoes" || s.source === "metacritic" ? "reviews" : "ratings"})` : `${s.label}: ${s.value}`;
        return s.url ? (
          <a key={s.source} className="film-x-score" href={s.url} target="_blank" rel="noopener noreferrer" title={title}>
            {body}
          </a>
        ) : (
          <span key={s.source} className="film-x-score" title={title}>
            {body}
          </span>
        );
      })}
    </div>
  );
}

/* ── About this film (Wikipedia) ──────────────────────────────────────── */

export function FilmAbout({ extras }: { extras: FilmExtras | null }) {
  const [open, setOpen] = useState(false);
  const about = extras?.about;
  if (!about) return null;
  const long = about.extract.length > 420;
  return (
    <section className="film-x-about" aria-label="About this film">
      <h4 style={sectionLabel}>About this film</h4>
      <p className="film-x-about-text" data-clamped={long && !open ? "" : undefined}>
        {about.extract}
      </p>
      <div className="film-x-about-foot">
        {long && (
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

/* ── Awards, box office, budget ───────────────────────────────────────── */

export function FilmFacts({ extras }: { extras: FilmExtras | null }) {
  if (!extras) return null;
  const { awards, boxOffice, budget } = extras;
  const money = [
    ...(boxOffice ? [{ label: "Box office", value: formatMoney(boxOffice) }] : []),
    ...(budget ? [{ label: "Budget", value: formatMoney(budget) }] : []),
  ];
  const groups = awards?.groups ?? [];
  if (groups.length === 0 && money.length === 0) return null;
  return (
    <div className="film-x-facts">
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
          {awards && awards.otherCount > 0 && (
            <span className="film-x-award-more">
              +{awards.otherCount} other award{awards.otherCount === 1 ? "" : "s"}
            </span>
          )}
        </div>
      )}
      {money.length > 0 && (
        <div className="film-x-money">
          {money.map((m) => (
            <div key={m.label}>
              <div style={{ ...sectionLabel, marginBottom: "3px" }}>{m.label}</div>
              <div className="film-x-money-value">{m.value}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ── Series in order ──────────────────────────────────────────────────── */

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
              <div className="film-x-series-poster">
                {e.poster_path ? <img src={posterUrl(e.poster_path, "w185")} alt="" loading="lazy" /> : <span>{e.title}</span>}
                <span className="film-x-series-num">{i + 1}</span>
              </div>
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

/* ── Elsewhere (review sites, Wikipedia) ──────────────────────────────── */

export function FilmLinks({ extras, imdbId }: { extras: FilmExtras | null; imdbId?: string | null }) {
  const links = [
    ...(imdbId && /^tt\d+$/.test(imdbId) ? [{ site: "imdb", label: "IMDb", url: `https://www.imdb.com/title/${imdbId}/` }] : []),
    ...(extras?.links ?? []),
  ];
  // IMDb alone adds nothing new to the sheet.
  if (!extras || links.length < 2) return null;
  return (
    <div className="film-x-links">
      <span style={sectionLabel}>Elsewhere</span>
      <div className="film-x-links-row">
        {links.map((l) => (
          <a key={l.site} href={l.url} target="_blank" rel="noopener noreferrer" className="film-x-link">
            {l.label}
            <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M7 17 17 7M8 7h9v9" />
            </svg>
          </a>
        ))}
      </div>
    </div>
  );
}
