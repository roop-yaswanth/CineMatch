"use client";

import React, { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion } from "framer-motion";
import { useMounted } from "@/lib/useMounted";

const MOBILE_QUERY = "(max-width: 640px)";

function subscribeMobile(onChange: () => void) {
  const mq = window.matchMedia(MOBILE_QUERY);
  mq.addEventListener("change", onChange);
  return () => mq.removeEventListener("change", onChange);
}

/** True if the viewport is phone-sized (≤ 640 px wide). False on the server. */
function useIsMobile() {
  return useSyncExternalStore(
    subscribeMobile,
    () => window.matchMedia(MOBILE_QUERY).matches,
    () => false,
  );
}

export interface StreamEpisodeItem {
  id: number;
  episode_number: number;
  name: string;
  air_date?: string | null;
  runtime?: number | null;
}

export interface StreamSeasonItem {
  season_number: number;
  name: string;
  episode_count: number;
}

export interface StreamPlayerOverlayProps {
  tmdbId: number | string;
  title: string;
  poster?: string | null;
  kind?: "movie" | "tv";
  isAnime?: boolean;
  anilistId?: number | string | null;
  year?: number | string | null;
  season?: number | null;
  episode?: number | null;
  episodeTitle?: string | null;
  seasons?: StreamSeasonItem[];
  episodes?: StreamEpisodeItem[];
  onSelectEpisode?: (season: number, episode: number, name?: string) => void;
  onClose: () => void;
  zIndex?: number;
}

/**
 * Basic responsive VideoPlayer embed component.
 */
export function VideoPlayer({
  tmdbId,
  kind,
  isAnime,
  anilistId,
  year,
  season,
  episode,
  title,
  poster,
  autoplay = true,
}: {
  tmdbId: number | string;
  kind?: "movie" | "tv";
  isAnime?: boolean;
  anilistId?: number | string | null;
  year?: number | string | null;
  season?: number | null;
  episode?: number | null;
  title?: string;
  poster?: string | null;
  autoplay?: boolean;
}) {
  const isTv = kind === "tv" || (kind !== "movie" && season != null && episode != null);

  // If anime, resolve AniList ID (for One Piece 1999, TMDB 37854 maps to AniList ID 21)
  const effectiveAnimeId =
    anilistId ||
    (String(tmdbId) === "37854" || (title && title.toLowerCase().includes("one piece") && (!year || Number(year) <= 2000)) ? 21 : tmdbId);

  let src = "";
  if (isAnime) {
    const query = new URLSearchParams();
    query.set("id", String(effectiveAnimeId));
    query.set("type", isTv ? "tv" : "movie");
    if (isTv && season != null) query.set("season", String(season));
    if (isTv && episode != null) query.set("episode", String(episode));
    if (title) query.set("title", title);
    if (poster) query.set("poster", poster);
    query.set("autoplay", autoplay ? "1" : "0");
    query.set("muted", "0");
    query.set("controls", "1");
    query.set("playsinline", "1");
    query.set("inline", "1");
    query.set("mobile", "0");
    src = `https://framextv.xyz/embed/anime?${query.toString()}`;
  } else {
    const base = isTv && season != null && episode != null
      ? `https://framextv.xyz/embed/${tmdbId}/${season}/${episode}`
      : `https://framextv.xyz/embed/${tmdbId}`;

    const query = new URLSearchParams();
    query.set("autoplay", autoplay ? "1" : "0");
    query.set("muted", "0");
    query.set("controls", "1");
    query.set("playsinline", "1");
    query.set("inline", "1");
    query.set("mobile", "0");
    if (title) query.set("title", title);
    if (poster) query.set("poster", poster);
    src = `${base}?${query.toString()}`;
  }

  return (
    <div className="relative w-full aspect-video rounded-xl overflow-hidden bg-black border border-white/10 shadow-2xl">
      <iframe
        src={src}
        className="w-full h-full border-0 block"
        sandbox="allow-scripts allow-same-origin allow-presentation"
        allow="autoplay; fullscreen; picture-in-picture"
        allowFullScreen
        // eslint-disable-next-line @typescript-eslint/ban-ts-comment
        // @ts-ignore — non-standard but required on iOS to prevent native player hijack
        playsInline
        title={title ? `${title} stream` : "frameXTV Stream Player"}
      />
    </div>
  );
}

/**
 * Fullscreen cinema stream player overlay embedding frameXTV with native controls,
 * with dedicated anime servers support (Grand Warden, Healer, Wizard, etc.).
 */
export function StreamPlayerOverlay({
  tmdbId,
  title,
  poster,
  kind,
  isAnime = false,
  anilistId,
  year,
  season,
  episode,
  episodeTitle,
  seasons,
  episodes,
  onSelectEpisode,
  onClose,
  zIndex = 300,
}: StreamPlayerOverlayProps) {
  const mounted = useMounted();
  const isMobile = useIsMobile();
  const [animeMode, setAnimeMode] = useState<boolean>(Boolean(isAnime));
  const [showEpisodeDrawer, setShowEpisodeDrawer] = useState<boolean>(false);

  // AniList ID resolution for frameXTV anime servers
  const [resolvedAnilistId, setResolvedAnilistId] = useState<number | string | null>(() => {
    if (anilistId) return anilistId;
    // TMDB 37854 is classic 1999 One Piece -> AniList ID 21
    if (String(tmdbId) === "37854") return 21;
    const lower = title.toLowerCase().trim();
    if (lower === "one piece" && (!year || Number(year) <= 2000)) return 21;
    if (lower === "the one piece") return 171630;
    return null;
  });

  // Fetch AniList ID if not pre-resolved
  useEffect(() => {
    if (isAnime && !resolvedAnilistId && title) {
      let cancelled = false;
      const params = new URLSearchParams({ title, tmdbId: String(tmdbId) });
      if (year) params.set("year", String(year));
      fetch(`/api/tmdb/anime?${params.toString()}`)
        .then((res) => res.json())
        .then((data) => {
          if (!cancelled && data.success && data.anilistId) {
            setResolvedAnilistId(data.anilistId);
          }
        })
        .catch(() => { });
      return () => {
        cancelled = true;
      };
    }
  }, [isAnime, resolvedAnilistId, title, year, tmdbId]);

  // Local navigation override when user picks episodes inside player
  const [overrideTarget, setOverrideTarget] = useState<{
    season: number;
    episode: number;
    title?: string | null;
  } | null>(null);

  // Explicitly check kind or whether season/episode was provided
  const isTv = kind === "tv" || (kind !== "movie" && ((season != null && episode != null) || Boolean(overrideTarget)));

  const activeSeason = isTv ? (overrideTarget?.season ?? season ?? 1) : null;
  const activeEpisode = isTv ? (overrideTarget?.episode ?? episode ?? 1) : null;
  const activeEpTitle = isTv ? (overrideTarget ? overrideTarget.title : episodeTitle) : null;

  // Keyboard shortcut listener (Escape to close)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        if (showEpisodeDrawer) {
          setShowEpisodeDrawer(false);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, showEpisodeDrawer]);

  const handlePickSpecificEpisode = (epNum: number, name?: string) => {
    if (activeSeason == null) return;
    setOverrideTarget({ season: activeSeason, episode: epNum, title: name ?? null });
    setShowEpisodeDrawer(false);
    onSelectEpisode?.(activeSeason, epNum, name);
  };

  // Embed URL generation: switches to framextv's dedicated anime servers when animeMode is on
  const embedSrc = useMemo(() => {
    if (animeMode) {
      // Use resolved AniList ID if available, otherwise fall back to tmdbId
      const activeId =
        resolvedAnilistId ||
        anilistId ||
        (String(tmdbId) === "37854" || (title && title.toLowerCase().includes("one piece") && (!year || Number(year) <= 2000)) ? 21 : tmdbId);

      const query = new URLSearchParams();
      query.set("id", String(activeId));
      query.set("type", isTv ? "tv" : "movie");
      if (isTv && activeSeason != null) query.set("season", String(activeSeason));
      if (isTv && activeEpisode != null) query.set("episode", String(activeEpisode));
      query.set("title", title);
      if (poster) query.set("poster", poster);
      query.set("autoplay", "1");
      query.set("muted", "0");
      query.set("controls", "1");
      query.set("playsinline", "1");
      query.set("inline", "1");
      query.set("mobile", "0");
      return `https://framextv.xyz/embed/anime?${query.toString()}`;
    }

    const base = isTv && activeSeason != null && activeEpisode != null
      ? `https://framextv.xyz/embed/${tmdbId}/${activeSeason}/${activeEpisode}`
      : `https://framextv.xyz/embed/${tmdbId}`;

    const query = new URLSearchParams();
    query.set("autoplay", "1");
    query.set("muted", "0");
    query.set("controls", "1");
    query.set("playsinline", "1");
    query.set("inline", "1");
    query.set("mobile", "0");

    const fullTitle = isTv && activeSeason != null && activeEpisode != null
      ? `${title} - S${activeSeason}E${activeEpisode}${activeEpTitle ? ` : ${activeEpTitle}` : ""}`
      : title;
    query.set("title", fullTitle);
    if (poster) query.set("poster", poster);

    return `${base}?${query.toString()}`;
  }, [animeMode, isTv, tmdbId, resolvedAnilistId, anilistId, year, activeSeason, activeEpisode, title, activeEpTitle, poster]);

  if (!mounted) return null;

  // ── Mobile layout ──────────────────────────────────────────────────
  // On phones the 16:9 aspect-ratio box makes the player very short
  // and clips frameXTV's own settings popups (Speed, Subtitles, etc.).
  // Instead we fill the whole screen so the player has room to render
  // its overlays. The header collapses to icon-only buttons.
  if (isMobile) {
    return createPortal(
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={{ duration: 0.18 }}
        style={{
          position: "fixed",
          inset: 0,
          zIndex,
          background: "#000",
          display: "flex",
          flexDirection: "column",
          boxSizing: "border-box",
        }}
      >
        {/* Compact mobile header */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "8px",
            // Installed iOS app draws under the status bar / Dynamic Island.
            padding: "calc(10px + env(safe-area-inset-top, 0px)) 12px 10px",
            flexShrink: 0,
            background: "rgba(5,7,10,0.92)",
            borderBottom: "1px solid rgba(255,255,255,0.08)",
          }}
        >
          {/* Left: badge + title */}
          <div style={{ display: "flex", alignItems: "center", gap: "8px", minWidth: 0, flex: 1 }}>
            <span
              style={{
                fontSize: "9px",
                fontWeight: 800,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                padding: "3px 7px",
                borderRadius: "5px",
                background: animeMode
                  ? "linear-gradient(135deg, #ec4899 0%, #8b5cf6 100%)"
                  : "linear-gradient(135deg, #e50914 0%, #b81d24 100%)",
                color: "#fff",
                flexShrink: 0,
              }}
            >
              {animeMode ? (isTv ? "Anime" : "Anime") : isTv ? "TV" : "HD"}
            </span>
            <span
              style={{
                fontSize: "14px",
                fontWeight: 700,
                color: "#fff",
                whiteSpace: "nowrap",
                overflow: "hidden",
                textOverflow: "ellipsis",
              }}
            >
              {isTv && activeSeason != null && activeEpisode != null
                ? `${title} · S${activeSeason}E${activeEpisode}`
                : title}
            </span>
          </div>

          {/* Right: icon-only buttons */}
          <div style={{ display: "flex", alignItems: "center", gap: "6px", flexShrink: 0 }}>
            {/* Anime server toggle */}
            <button
              type="button"
              onClick={() => setAnimeMode((v) => !v)}
              aria-label={animeMode ? "Switch to standard servers" : "Switch to Anime servers"}
              title={animeMode ? "Switch to standard servers" : "Switch to Anime servers"}
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "50%",
                background: animeMode
                  ? "linear-gradient(135deg, #ec4899 0%, #7c3aed 100%)"
                  : "rgba(255,255,255,0.1)",
                border: animeMode
                  ? "1px solid rgba(236,72,153,0.5)"
                  : "1px solid rgba(255,255,255,0.18)",
                color: "#fff",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                fontSize: "16px",
                lineHeight: 1,
              }}
            >
              {animeMode ? "⚡" : "🎌"}
            </button>

            {/* Episodes drawer toggle (TV only) */}
            {isTv && episodes && episodes.length > 0 && (
              <button
                type="button"
                onClick={() => setShowEpisodeDrawer((v) => !v)}
                aria-label="Episodes list"
                title="Episodes"
                style={{
                  width: "36px",
                  height: "36px",
                  borderRadius: "50%",
                  background: showEpisodeDrawer ? "rgba(255,255,255,0.22)" : "rgba(255,255,255,0.1)",
                  border: "1px solid rgba(255,255,255,0.18)",
                  color: "#fff",
                  cursor: "pointer",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                  <line x1="8" y1="6" x2="21" y2="6" />
                  <line x1="8" y1="12" x2="21" y2="12" />
                  <line x1="8" y1="18" x2="21" y2="18" />
                  <line x1="3" y1="6" x2="3.01" y2="6" />
                  <line x1="3" y1="12" x2="3.01" y2="12" />
                  <line x1="3" y1="18" x2="3.01" y2="18" />
                </svg>
              </button>
            )}

            {/* Close */}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close stream player"
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "50%",
                background: "rgba(255,255,255,0.1)",
                border: "1px solid rgba(255,255,255,0.18)",
                color: "#fff",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          </div>
        </div>

        {/* Full-height iframe — no aspect-ratio or overflow:hidden clipping */}
        <div style={{ position: "relative", flex: 1, minHeight: 0, background: "#000" }}>
          <iframe
            key={embedSrc}
            src={embedSrc}
            title={title}
            style={{ width: "100%", height: "100%", border: "none", display: "block" }}
            sandbox="allow-scripts allow-same-origin allow-presentation"
            // Intentionally NO allowFullScreen / "fullscreen" on mobile.
            // Our overlay already fills position:fixed inset:0 (100dvh) so the
            // user is already fullscreen. Granting it causes iOS Safari to hand
            // off to the native AVPlayer UI, breaking the embed's own controls.
            allow="autoplay; picture-in-picture"
            // eslint-disable-next-line @typescript-eslint/ban-ts-comment
            // @ts-ignore
            playsInline
            referrerPolicy="origin"
          />

          {/* Episode drawer — full-height slide-in on mobile */}
          <AnimatePresence>
            {showEpisodeDrawer && isTv && episodes && (
              <motion.div
                initial={{ opacity: 0, x: "100%" }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: "100%" }}
                transition={{ type: "spring", damping: 28, stiffness: 320 }}
                style={{
                  position: "absolute",
                  inset: 0,
                  background: "rgba(5, 7, 10, 0.97)",
                  backdropFilter: "blur(16px)",
                  WebkitBackdropFilter: "blur(16px)",
                  zIndex: 20,
                  display: "flex",
                  flexDirection: "column",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    padding: "14px 16px",
                    borderBottom: "1px solid rgba(255,255,255,0.1)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                  }}
                >
                  <span style={{ fontSize: "14px", fontWeight: 700, color: "#fff" }}>
                    {seasons && seasons.length > 1
                      ? `Season ${activeSeason} of ${seasons.length}`
                      : `Season ${activeSeason} Episodes`}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowEpisodeDrawer(false)}
                    style={{
                      background: "none",
                      border: "none",
                      color: "rgba(255,255,255,0.7)",
                      cursor: "pointer",
                      padding: "6px",
                      fontSize: "18px",
                    }}
                  >
                    ✕
                  </button>
                </div>
                <div
                  style={{
                    flex: 1,
                    overflowY: "auto",
                    WebkitOverflowScrolling: "touch",
                    padding: "8px",
                    display: "flex",
                    flexDirection: "column",
                    gap: "6px",
                  }}
                >
                  {episodes.map((ep) => {
                    const isSelected = ep.episode_number === activeEpisode;
                    return (
                      <button
                        key={ep.id}
                        type="button"
                        onClick={() => handlePickSpecificEpisode(ep.episode_number, ep.name)}
                        style={{
                          textAlign: "left",
                          padding: "14px 14px",
                          borderRadius: "12px",
                          background: isSelected ? "rgba(229,9,20,0.2)" : "rgba(255,255,255,0.05)",
                          border: isSelected ? "1px solid rgba(229,9,20,0.4)" : "1px solid rgba(255,255,255,0.08)",
                          color: isSelected ? "#fff" : "rgba(255,255,255,0.85)",
                          cursor: "pointer",
                          transition: "all 120ms ease",
                          touchAction: "manipulation",
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                          <span style={{ fontSize: "14px", fontWeight: isSelected ? 700 : 500 }}>
                            {ep.episode_number}. {ep.name}
                          </span>
                          {isSelected && (
                            <span style={{ fontSize: "10px", color: "#e50914", fontWeight: 700, flexShrink: 0, marginLeft: "8px" }}>▶ PLAYING</span>
                          )}
                        </div>
                        {ep.runtime && (
                          <div style={{ fontSize: "12px", color: "rgba(255,255,255,0.45)", marginTop: "3px" }}>
                            {ep.runtime} min
                          </div>
                        )}
                      </button>
                    );
                  })}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </motion.div>,
      document.body
    );
  }

  // ── Desktop layout (unchanged) ──────────────────────────────────────
  return createPortal(
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.22 }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex,
        background: "rgba(5, 7, 10, 0.96)",
        backdropFilter: "blur(20px)",
        WebkitBackdropFilter: "blur(20px)",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        padding: "16px",
        boxSizing: "border-box",
        overflowY: "auto",
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        style={{
          width: "100%",
          maxWidth: "1100px",
          display: "flex",
          flexDirection: "column",
          gap: "12px",
          position: "relative",
        }}
      >
        {/* Top Header Bar */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "12px",
            padding: "4px 2px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: 0 }}>
            {/* Format Badge */}
            <span
              style={{
                fontSize: "10.5px",
                fontWeight: 800,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                padding: "3px 8px",
                borderRadius: "6px",
                background: animeMode
                  ? "linear-gradient(135deg, #ec4899 0%, #8b5cf6 100%)"
                  : "linear-gradient(135deg, #e50914 0%, #b81d24 100%)",
                color: "#fff",
                boxShadow: animeMode ? "0 2px 10px rgba(236,72,153,0.4)" : "0 2px 8px rgba(229,9,20,0.35)",
                flexShrink: 0,
              }}
            >
              {animeMode
                ? isTv && activeSeason != null && activeEpisode != null
                  ? `Anime · S${activeSeason} E${activeEpisode}`
                  : "Anime · Movie"
                : isTv && activeSeason != null && activeEpisode != null
                  ? `TV · S${activeSeason} E${activeEpisode}`
                  : "Movie · HD"}
            </span>

            {/* Title / Episode Title */}
            <div style={{ minWidth: 0 }}>
              <h2
                style={{
                  margin: 0,
                  fontSize: "16px",
                  fontWeight: 700,
                  color: "#fff",
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  letterSpacing: "-0.01em",
                }}
              >
                {title}
              </h2>
              {isTv && activeEpTitle && (
                <p
                  style={{
                    margin: "2px 0 0",
                    fontSize: "12px",
                    color: "rgba(255,255,255,0.65)",
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                  }}
                >
                  Episode {activeEpisode}: {activeEpTitle}
                </p>
              )}
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "8px", flexShrink: 0 }}>
            {/* Anime Server Switcher Button */}
            <button
              type="button"
              onClick={() => setAnimeMode((v) => !v)}
              title={animeMode ? "Switch to standard movie/show servers" : "Switch to dedicated Anime servers (Grand Warden, Healer, Wizard, etc.)"}
              style={{
                display: "flex",
                alignItems: "center",
                gap: "5px",
                padding: "6px 11px",
                borderRadius: "999px",
                background: animeMode ? "linear-gradient(135deg, #ec4899 0%, #7c3aed 100%)" : "rgba(255,255,255,0.08)",
                border: animeMode ? "1px solid rgba(236,72,153,0.5)" : "1px solid rgba(255,255,255,0.15)",
                color: "#fff",
                fontSize: "11px",
                fontWeight: 700,
                cursor: "pointer",
                transition: "all 140ms ease",
                boxShadow: animeMode ? "0 2px 10px rgba(124,58,237,0.3)" : "none",
              }}
            >
              <span>{animeMode ? "⚡ Anime Servers" : "Switch to Anime Servers"}</span>
            </button>

            {/* TV Episodes Drawer Button */}
            {isTv && episodes && episodes.length > 0 && (
              <button
                type="button"
                onClick={() => setShowEpisodeDrawer((v) => !v)}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "6px",
                  padding: "6px 12px",
                  borderRadius: "999px",
                  background: showEpisodeDrawer ? "rgba(255,255,255,0.22)" : "rgba(255,255,255,0.08)",
                  border: "1px solid rgba(255,255,255,0.15)",
                  color: "#fff",
                  fontSize: "12px",
                  fontWeight: 600,
                  cursor: "pointer",
                  transition: "all 140ms ease",
                }}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                  <line x1="8" y1="6" x2="21" y2="6" />
                  <line x1="8" y1="12" x2="21" y2="12" />
                  <line x1="8" y1="18" x2="21" y2="18" />
                  <line x1="3" y1="6" x2="3.01" y2="6" />
                  <line x1="3" y1="12" x2="3.01" y2="12" />
                  <line x1="3" y1="18" x2="3.01" y2="18" />
                </svg>
                <span>Episodes ({episodes.length})</span>
              </button>
            )}

            {/* Close Button */}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close stream player"
              style={{
                width: "36px",
                height: "36px",
                borderRadius: "50%",
                background: "rgba(255, 255, 255, 0.08)",
                border: "1px solid rgba(255, 255, 255, 0.15)",
                color: "#fff",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                transition: "background 140ms ease, transform 140ms ease",
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.background = "rgba(255, 255, 255, 0.18)";
                e.currentTarget.style.transform = "scale(1.05)";
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.background = "rgba(255, 255, 255, 0.08)";
                e.currentTarget.style.transform = "scale(1)";
              }}
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          </div>
        </div>

        {/* 16:9 Cinema Container */}
        <div
          style={{
            position: "relative",
            width: "100%",
            aspectRatio: "16 / 9",
            borderRadius: "18px",
            overflow: "hidden",
            background: "#000",
            border: "1px solid rgba(255, 255, 255, 0.12)",
            boxShadow: "0 24px 70px rgba(0, 0, 0, 0.85), 0 0 0 1px rgba(255, 255, 255, 0.05)",
          }}
        >
          <iframe
            key={embedSrc}
            src={embedSrc}
            title={title}
            style={{
              width: "100%",
              height: "100%",
              border: "none",
              display: "block",
            }}
            sandbox="allow-scripts allow-same-origin allow-presentation"
            allow="autoplay; fullscreen; picture-in-picture"
            allowFullScreen
            referrerPolicy="origin"
          />

          {/* Episode Drawer Panel (if open for TV shows) */}
          <AnimatePresence>
            {showEpisodeDrawer && isTv && episodes && (
              <motion.div
                initial={{ opacity: 0, x: 260 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: 260 }}
                transition={{ type: "spring", damping: 28, stiffness: 320 }}
                style={{
                  position: "absolute",
                  top: 0,
                  right: 0,
                  bottom: 0,
                  width: "min(340px, 85%)",
                  background: "rgba(12, 14, 20, 0.94)",
                  backdropFilter: "blur(24px)",
                  borderLeft: "1px solid rgba(255, 255, 255, 0.14)",
                  zIndex: 20,
                  display: "flex",
                  flexDirection: "column",
                  overflow: "hidden",
                }}
              >
                <div
                  style={{
                    padding: "14px 16px",
                    borderBottom: "1px solid rgba(255, 255, 255, 0.1)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                  }}
                >
                  <span style={{ fontSize: "13px", fontWeight: 700, color: "#fff" }}>
                    {seasons && seasons.length > 1
                      ? `Season ${activeSeason} of ${seasons.length}`
                      : `Season ${activeSeason} Episodes`}
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowEpisodeDrawer(false)}
                    style={{
                      background: "none",
                      border: "none",
                      color: "rgba(255,255,255,0.7)",
                      cursor: "pointer",
                      padding: "4px",
                    }}
                  >
                    ✕
                  </button>
                </div>
                <div
                  style={{
                    flex: 1,
                    overflowY: "auto",
                    padding: "8px",
                    display: "flex",
                    flexDirection: "column",
                    gap: "4px",
                  }}
                >
                  {episodes.map((ep) => {
                    const isSelected = ep.episode_number === activeEpisode;
                    return (
                      <button
                        key={ep.id}
                        type="button"
                        onClick={() => handlePickSpecificEpisode(ep.episode_number, ep.name)}
                        style={{
                          textAlign: "left",
                          padding: "10px 12px",
                          borderRadius: "10px",
                          background: isSelected ? "rgba(229, 9, 20, 0.2)" : "rgba(255, 255, 255, 0.04)",
                          border: isSelected ? "1px solid rgba(229, 9, 20, 0.4)" : "1px solid transparent",
                          color: isSelected ? "#fff" : "rgba(255, 255, 255, 0.8)",
                          cursor: "pointer",
                          transition: "all 120ms ease",
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                          <span style={{ fontSize: "12.5px", fontWeight: isSelected ? 700 : 600 }}>
                            {ep.episode_number}. {ep.name}
                          </span>
                          {isSelected && (
                            <span style={{ fontSize: "10px", color: "#e50914", fontWeight: 700 }}>PLAYING</span>
                          )}
                        </div>
                        {ep.runtime && (
                          <div style={{ fontSize: "11px", color: "rgba(255,255,255,0.45)", marginTop: "2px" }}>
                            {ep.runtime} min
                          </div>
                        )}
                      </button>
                    );
                  })}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </motion.div>,
    document.body
  );
}

export default StreamPlayerOverlay;
