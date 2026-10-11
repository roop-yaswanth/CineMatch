"use client";

import { useEffect, useRef, useState } from "react";
import { fetchTrailerKey } from "@/lib/api";

const YT_ORIGIN = "https://www.youtube-nocookie.com";
/** Skip the studio-logo cold open; most trailers hit real footage by ~6s. */
const START_AT_S = 6;
/** Give up (and keep the still backdrop) if playback hasn't started by then. */
const PLAY_TIMEOUT_MS = 7000;
/**
 * Preferred quality, best first. YouTube decides the final quality from the
 * player's rendered size (this iframe is laid out at full billboard size, so
 * it is 1080p-eligible) and bandwidth; the documented setPlaybackQuality is a
 * no-op, so we also send the player's quality-range command as a hint.
 * Unknown commands are ignored by the player, so this is safe if it changes.
 */
const QUALITY_PREFERENCE = ["highres", "hd2160", "hd1440", "hd1080"];

interface Props {
  tmdbId: number;
  /** True while the user wants a preview (hover intent / Preview button). */
  active: boolean;
  muted: boolean;
  /** Reports real playback state so the slide can fade its copy. */
  onPlayingChange: (playing: boolean) => void;
  /** No trailer, embed blocked, autoplay refused, or it ended. */
  onUnavailable?: () => void;
}

/**
 * Muted, chrome-less YouTube trailer laid over the billboard backdrop.
 *
 * The iframe stays invisible until the player itself reports PLAYING (via
 * the IFrame API's postMessage channel), so the user never sees a black
 * box, spinner or YouTube branding — the still backdrop simply comes alive.
 * Unavailable/blocked videos, timeouts and the end of the trailer all fall
 * back to the still image.
 */
export default function HeroTrailer({ tmdbId, active, muted, onPlayingChange, onUnavailable }: Props) {
  const [videoKey, setVideoKey] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const frameRef = useRef<HTMLIFrameElement>(null);
  const playingRef = useRef(false);

  // Resolve the trailer key as soon as a preview is wanted (cached per id).
  useEffect(() => {
    if (!active || videoKey || failed) return;
    let cancelled = false;
    fetchTrailerKey(tmdbId).then((key) => {
      if (cancelled) return;
      if (key) setVideoKey(key);
      else setFailed(true);
    });
    return () => { cancelled = true; };
  }, [active, tmdbId, videoKey, failed]);

  const mounted = active && !!videoKey && !failed;

  // Let the billboard drop its "previewing" state instead of showing a
  // "Stop preview" button for a video that will never appear.
  useEffect(() => {
    if (active && failed) onUnavailable?.();
  }, [active, failed, onUnavailable]);

  // Listen to the player's state through the IFrame API message channel.
  useEffect(() => {
    if (!mounted) return;
    const post = (func: string, args: unknown[]) =>
      frameRef.current?.contentWindow?.postMessage(JSON.stringify({ event: "command", func, args }), YT_ORIGIN);
    const requestHighQuality = () => {
      post("setPlaybackQualityRange", [QUALITY_PREFERENCE[QUALITY_PREFERENCE.length - 1], QUALITY_PREFERENCE[0]]);
      post("setPlaybackQuality", [QUALITY_PREFERENCE[QUALITY_PREFERENCE.length - 1]]);
    };
    const onMessage = (e: MessageEvent) => {
      if (e.origin !== YT_ORIGIN || e.source !== frameRef.current?.contentWindow) return;
      let data: { event?: string; info?: unknown } | null = null;
      try {
        data = typeof e.data === "string" ? JSON.parse(e.data) : e.data;
      } catch {
        return;
      }
      if (!data) return;
      const state =
        data.event === "onStateChange"
          ? data.info
          : data.event === "infoDelivery" && data.info && typeof data.info === "object"
            ? (data.info as { playerState?: number }).playerState
            : undefined;
      if (state === 1) {
        if (!playingRef.current) requestHighQuality();
        playingRef.current = true;
        setPlaying(true);
      }
      if (state === 0) setFailed(true); // ended → back to the still
      if (data.event === "onError") setFailed(true);
    };
    window.addEventListener("message", onMessage);
    const timeout = setTimeout(() => {
      if (!playingRef.current) setFailed(true);
    }, PLAY_TIMEOUT_MS);
    return () => {
      window.removeEventListener("message", onMessage);
      clearTimeout(timeout);
      playingRef.current = false;
      setPlaying(false);
    };
  }, [mounted]);

  useEffect(() => {
    onPlayingChange(mounted && playing);
  }, [mounted, playing, onPlayingChange]);

  // Mute / unmute through the player API (no reload, no re-buffer).
  useEffect(() => {
    if (!mounted || !playing) return;
    frameRef.current?.contentWindow?.postMessage(
      JSON.stringify({ event: "command", func: muted ? "mute" : "unMute", args: [] }),
      YT_ORIGIN
    );
  }, [muted, mounted, playing]);

  if (!mounted) return null;

  const src =
    `${YT_ORIGIN}/embed/${videoKey}?autoplay=1&mute=1&controls=0&playsinline=1` +
    `&rel=0&modestbranding=1&iv_load_policy=3&disablekb=1&fs=0&enablejsapi=1&start=${START_AT_S}`;

  return (
    <div className={`hero-trailer${playing ? " is-playing" : ""}`} aria-hidden>
      <iframe
        ref={frameRef}
        src={src}
        title="Trailer preview"
        tabIndex={-1}
        allow="autoplay; encrypted-media; picture-in-picture"
        referrerPolicy="strict-origin-when-cross-origin"
        onLoad={() => {
          // Subscribe to player events (what the IFrame API script does).
          frameRef.current?.contentWindow?.postMessage(
            JSON.stringify({ event: "listening", id: tmdbId, channel: "widget" }),
            YT_ORIGIN
          );
        }}
      />
    </div>
  );
}
