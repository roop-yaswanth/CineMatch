"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { fetchTrailerKey } from "@/lib/api";

const YT_ORIGIN = "https://www.youtube-nocookie.com";
/** Skip the studio-logo cold open; most trailers hit real footage by ~6s. */
const START_AT_S = 6;
/** Give up (and keep the still backdrop) if playback hasn't started by then.
 *  The first preview also downloads YouTube's player (~1 MB), which can take
 *  well over 7s on mobile networks; the button shows a spinner meanwhile. */
const PLAY_TIMEOUT_MS = 15000;
/** YouTube flashes its title bar and a play/pause bezel for the first
 *  seconds of playback (controls=0 can't turn those off). Keep the still
 *  up until they have faded, then reveal the footage. */
const REVEAL_DELAY_MS = 2500;
/**
 * Preferred quality, best first. YouTube decides the final quality from the
 * player's rendered size (this iframe is laid out at full billboard size, so
 * it is 1080p-eligible) and bandwidth; the documented setPlaybackQuality is a
 * no-op, so we also send the player's quality-range command as a hint.
 * Unknown commands are ignored by the player, so this is safe if it changes.
 */
const QUALITY_PREFERENCE = ["highres", "hd2160", "hd1440", "hd1080"];

/**
 * YouTube picks the stream from the player's size in *device* pixels
 * (layout width × devicePixelRatio): a 393px phone player got 720p even
 * though 4K existed. So the iframe is laid out big enough for at least
 * 1920 device px — more when the box really has more (retina desktop →
 * 1440p, 4K screens → 2160p), never past 3840 — and scaled back down to
 * cover the box. Same look, sharpest stream that the screen can show.
 */
const MIN_DEVICE_W = 1920;
const MAX_DEVICE_W = 3840;
/** Over-scale to crop YouTube's title bar and corner logo. Phones show
 *  the full 16:9 frame, so the chrome sits closer to the edges there. */
const CROP_DESKTOP = 1.18;
const CROP_PHONE = 1.25;

function frameStyle(box: { w: number; h: number }): React.CSSProperties | undefined {
  if (!box.w || !box.h) return undefined;
  const coverW = Math.max(box.w, (box.h * 16) / 9);
  const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
  const deviceW = Math.min(MAX_DEVICE_W, Math.max(MIN_DEVICE_W, coverW * dpr));
  const layoutW = Math.round(deviceW / dpr);
  const crop = typeof window !== "undefined" && window.matchMedia("(max-width: 899px)").matches ? CROP_PHONE : CROP_DESKTOP;
  const scale = (coverW * crop) / layoutW;
  return {
    width: layoutW,
    height: Math.round((layoutW * 9) / 16),
    transform: `translate(-50%, -50%) scale(${scale.toFixed(4)})`,
  };
}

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
  const [box, setBox] = useState({ w: 0, h: 0 });
  // Track the trailer box so the oversized player keeps covering it.
  const boxRef = useCallback((el: HTMLDivElement | null) => {
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setBox((b) => (Math.abs(b.w - width) < 1 && Math.abs(b.h - height) < 1 ? b : { w: width, h: height }));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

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
      if (state === 1 && !playingRef.current) {
        requestHighQuality();
        playingRef.current = true;
        revealTimer = setTimeout(() => setPlaying(true), REVEAL_DELAY_MS);
      }
      if (state === 0) setFailed(true); // ended → back to the still
      if (data.event === "onError") setFailed(true);
    };
    let revealTimer: ReturnType<typeof setTimeout> | undefined;
    window.addEventListener("message", onMessage);
    const timeout = setTimeout(() => {
      if (!playingRef.current) setFailed(true);
    }, PLAY_TIMEOUT_MS);
    return () => {
      window.removeEventListener("message", onMessage);
      clearTimeout(timeout);
      clearTimeout(revealTimer);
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
    <div ref={boxRef} className={`hero-trailer${playing ? " is-playing" : ""}`} aria-hidden>
      <iframe
        ref={frameRef}
        style={frameStyle(box)}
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
