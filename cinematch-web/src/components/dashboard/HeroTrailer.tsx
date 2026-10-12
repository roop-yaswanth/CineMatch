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
  /** Load the player now, paused and hidden, so `active` starts it at
   *  once. Only once trailers are allowed (the iframe talks to YouTube). */
  warm?: boolean;
  muted: boolean;
  /** Reports real playback state so the slide can fade its copy. */
  onPlayingChange: (playing: boolean) => void;
  /** No trailer, embed blocked, autoplay refused, or it ended. */
  onUnavailable?: () => void;
}

/** If a warmed player never answers the API handshake, reload it with
 *  plain autoplay after this long so the preview still starts. */
const HANDSHAKE_FALLBACK_MS = 4000;

/**
 * Muted, chrome-less YouTube trailer laid over the billboard backdrop.
 *
 * The player is loaded paused (autoplay=0) as soon as it is warm or wanted,
 * and started/paused with IFrame API commands, so a hover only has to press
 * play: the ~1 MB player download already happened in the background. The
 * iframe stays invisible until the player itself reports PLAYING, so the
 * user never sees a black box, spinner or YouTube branding — the still
 * backdrop simply comes alive. Unavailable/blocked videos, timeouts and the
 * end of the trailer all fall back to the still image.
 */
export default function HeroTrailer({ tmdbId, active, warm = false, muted, onPlayingChange, onUnavailable }: Props) {
  const [videoKey, setVideoKey] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const [ready, setReady] = useState(false);
  const [forceAutoplay, setForceAutoplay] = useState(false);
  const frameRef = useRef<HTMLIFrameElement>(null);
  const playingRef = useRef(false);
  const activeRef = useRef(active);
  const mutedRef = useRef(muted);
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

  useEffect(() => {
    activeRef.current = active;
    mutedRef.current = muted;
  }, [active, muted]);

  const wanted = active || warm;

  // Resolve the trailer key as soon as a preview may be wanted (cached per id).
  useEffect(() => {
    if (!wanted || videoKey || failed) return;
    let cancelled = false;
    fetchTrailerKey(tmdbId).then((key) => {
      if (cancelled) return;
      if (key) setVideoKey(key);
      else setFailed(true);
    });
    return () => { cancelled = true; };
  }, [wanted, tmdbId, videoKey, failed]);

  const mounted = wanted && !!videoKey && !failed;

  // Let the billboard drop its "previewing" state instead of showing a
  // "Stop preview" button for a video that will never appear.
  useEffect(() => {
    if (active && failed) onUnavailable?.();
  }, [active, failed, onUnavailable]);

  const post = useCallback((func: string, args: unknown[] = []) => {
    frameRef.current?.contentWindow?.postMessage(JSON.stringify({ event: "command", func, args }), YT_ORIGIN);
  }, []);

  // Player events through the IFrame API message channel, for as long as
  // the iframe exists. The player only starts listening once its script has
  // run, so say "listening" until it answers (what the API script does).
  useEffect(() => {
    if (!mounted) return;
    let answered = false;
    let revealTimer: ReturnType<typeof setTimeout> | undefined;
    const onMessage = (e: MessageEvent) => {
      if (e.origin !== YT_ORIGIN || e.source !== frameRef.current?.contentWindow) return;
      let data: { event?: string; info?: unknown } | null = null;
      try {
        data = typeof e.data === "string" ? JSON.parse(e.data) : e.data;
      } catch {
        return;
      }
      if (!data) return;
      answered = true;
      if (data.event === "onReady" || data.event === "initialDelivery") setReady(true);
      const state =
        data.event === "onStateChange"
          ? data.info
          : data.event === "infoDelivery" && data.info && typeof data.info === "object"
            ? (data.info as { playerState?: number }).playerState
            : undefined;
      if (state === 1 && !playingRef.current) {
        if (!activeRef.current) {
          post("pauseVideo"); // stopped while it was starting
          return;
        }
        post("setPlaybackQualityRange", [QUALITY_PREFERENCE[QUALITY_PREFERENCE.length - 1], QUALITY_PREFERENCE[0]]);
        post("setPlaybackQuality", [QUALITY_PREFERENCE[QUALITY_PREFERENCE.length - 1]]);
        playingRef.current = true;
        clearTimeout(revealTimer);
        revealTimer = setTimeout(() => setPlaying(true), REVEAL_DELAY_MS);
      }
      if (state === 2) {
        playingRef.current = false;
        clearTimeout(revealTimer);
        setPlaying(false);
      }
      if (state === 0) setFailed(true); // ended → back to the still
      if (data.event === "onError") setFailed(true);
    };
    window.addEventListener("message", onMessage);
    let tries = 0;
    const hello = setInterval(() => {
      if (answered || ++tries > 60) {
        clearInterval(hello);
        return;
      }
      frameRef.current?.contentWindow?.postMessage(
        JSON.stringify({ event: "listening", id: tmdbId, channel: "widget" }),
        YT_ORIGIN
      );
    }, 250);
    return () => {
      window.removeEventListener("message", onMessage);
      clearInterval(hello);
      clearTimeout(revealTimer);
      playingRef.current = false;
      setPlaying(false);
      setReady(false);
    };
  }, [mounted, forceAutoplay, tmdbId, post]);

  // Start / stop with the user's intent. Play is always muted first
  // (browsers allow muted autoplay); the sound toggle unmutes after.
  useEffect(() => {
    if (!mounted) return;
    if (!active) {
      // Hidden at once (is-playing needs `active`); the PAUSED event resets
      // the reveal so the next start waits out YouTube's title bar again.
      if (ready) post("pauseVideo");
      return;
    }
    if (ready) {
      if (mutedRef.current) post("mute");
      post("playVideo");
    }
    const fallback = setTimeout(() => {
      if (!playingRef.current && !ready) setForceAutoplay(true);
    }, HANDSHAKE_FALLBACK_MS);
    const timeout = setTimeout(() => {
      if (!playingRef.current) setFailed(true);
    }, PLAY_TIMEOUT_MS);
    return () => {
      clearTimeout(fallback);
      clearTimeout(timeout);
    };
  }, [active, ready, mounted, post]);

  useEffect(() => {
    onPlayingChange(mounted && active && playing);
  }, [mounted, active, playing, onPlayingChange]);

  // Mute / unmute through the player API (no reload, no re-buffer).
  useEffect(() => {
    if (!mounted || !playing) return;
    post(muted ? "mute" : "unMute");
  }, [muted, mounted, playing, post]);

  if (!mounted) return null;

  const src =
    `${YT_ORIGIN}/embed/${videoKey}?autoplay=${forceAutoplay ? 1 : 0}&mute=1&controls=0&playsinline=1` +
    `&rel=0&modestbranding=1&iv_load_policy=3&disablekb=1&fs=0&enablejsapi=1&start=${START_AT_S}`;

  return (
    <div ref={boxRef} className={`hero-trailer${playing && active ? " is-playing" : ""}`} aria-hidden>
      <iframe
        ref={frameRef}
        style={frameStyle(box)}
        src={src}
        title="Trailer preview"
        tabIndex={-1}
        allow="autoplay; encrypted-media; picture-in-picture"
        referrerPolicy="strict-origin-when-cross-origin"
      />
    </div>
  );
}
