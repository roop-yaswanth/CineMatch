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
 *  up until they have faded, then reveal the footage. A player that was
 *  primed (already played, then paused) resumes without that chrome. */
const REVEAL_DELAY_MS = 2500;
const REVEAL_RESUME_MS = 500;
/** Never show footage below 720p: YouTube starts streams low and steps up,
 *  so the still stays until the stream is HD, or this long has passed. */
const HD_LEVELS = new Set(["hd720", "hd1080", "hd1440", "hd2160", "highres"]);
const HD_WAIT_MAX_MS = 6000;
/** Priming: a hidden muted run until the stream reaches HD (or this cap),
 *  then pause at the start of the footage, buffered and ready. */
const PRIME_MAX_MS = 6000;
/** A warm player that never starts (blocked, offline) stops holding up
 *  the next slide's priming after this long. */
const PRIME_GIVE_UP_MS = 15000;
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
  /** True while the user wants a preview (hover intent / ▶ button). */
  active: boolean;
  /** Load and prime the player now (muted, hidden), so `active` starts HD
   *  footage at once. Only once trailers are allowed (it talks to YouTube). */
  warm?: boolean;
  muted: boolean;
  /** Reports real playback state so the slide can fade its copy. */
  onPlayingChange: (playing: boolean) => void;
  /** No trailer, embed blocked, autoplay refused, or it ended. */
  onUnavailable?: () => void;
  /** Priming finished (or gave up): the carousel warms the next slide. */
  onPrimed?: () => void;
}

/**
 * Muted, chrome-less YouTube trailer for one hero slide.
 *
 * The embed autoplays muted (the one start browsers reliably allow; a
 * scripted playVideo() on a never-played player was refused on some setups,
 * so previews never started). While only warm, it plays hidden until the
 * stream steps up to HD, then pauses at the start of the footage: a primed,
 * buffered player. Hover / ▶ resumes it; leaving pauses it again.
 *
 * The iframe stays invisible until the player reports PLAYING at HD, so the
 * user never sees a black box, spinner, low-res frames or YouTube chrome.
 */
export default function HeroTrailer({ tmdbId, active, warm = false, muted, onPlayingChange, onUnavailable, onPrimed }: Props) {
  const [videoKey, setVideoKey] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [failed, setFailed] = useState(false);
  const [ready, setReady] = useState(false);
  const frameRef = useRef<HTMLIFrameElement>(null);
  const playingRef = useRef(false); // player state is PLAYING
  const shownRef = useRef(false); // footage revealed
  const primedRef = useRef(false);
  const wasActiveRef = useRef(false);
  const qualityRef = useRef<string>("unknown");
  const activeRef = useRef(active);
  const mutedRef = useRef(muted);
  const onPrimedRef = useRef(onPrimed);
  /** Reveal entry point from the message effect (needs its timers). */
  const revealRef = useRef<(() => void) | null>(null);
  /** Bumped when the iframe reloads (anything that moves it in the DOM
   *  does that). The new document is a brand-new player: it autoplays
   *  hidden, knows nothing of our handshake and would keep running —
   *  with sound, once the user had unmuted — unless we talk to it again. */
  const [reloadGen, setReloadGen] = useState(0);
  const loadsRef = useRef(0);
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
    onPrimedRef.current = onPrimed;
  }, [active, muted, onPrimed]);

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

  useEffect(() => {
    if (active && failed) onUnavailable?.();
  }, [active, failed, onUnavailable]);
  // A slide with no trailer must not hold up priming the others.
  useEffect(() => {
    if (failed) onPrimedRef.current?.();
  }, [failed]);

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
    let primeTimer: ReturnType<typeof setTimeout> | undefined;
    let playStartedAt = 0;
    const isHd = () => HD_LEVELS.has(qualityRef.current);

    const finishPrime = () => {
      clearTimeout(primeTimer);
      if (primedRef.current || activeRef.current) return;
      primedRef.current = true;
      post("pauseVideo");
      post("seekTo", [START_AT_S, true]);
      onPrimedRef.current?.();
    };
    // Reveal once the stream is HD (or it has had its chance to get there).
    const tryReveal = (delay: number) => {
      clearTimeout(revealTimer);
      revealTimer = setTimeout(function check() {
        if (!playingRef.current || !activeRef.current) return;
        if (isHd() || performance.now() - playStartedAt > HD_WAIT_MAX_MS) {
          shownRef.current = true;
          setPlaying(true);
        } else {
          revealTimer = setTimeout(check, 250);
        }
      }, delay);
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
      answered = true;
      const info = data.info && typeof data.info === "object" ? (data.info as { playerState?: number; playbackQuality?: string }) : null;
      if (data.event === "onReady" || data.event === "initialDelivery") setReady(true);
      if (info?.playbackQuality) qualityRef.current = info.playbackQuality;
      if (data.event === "onPlaybackQualityChange" && typeof data.info === "string") qualityRef.current = data.info;
      const state = data.event === "onStateChange" ? data.info : info?.playerState;

      if (state === 1 && !playingRef.current) {
        playingRef.current = true;
        playStartedAt = performance.now();
        // Only the showing slide may ever be heard. Hidden runs (priming, a
        // reloaded player's autoplay) are forced silent: YouTube shares the
        // mute choice between its players, so the URL's mute=1 isn't enough.
        if (!activeRef.current || mutedRef.current) post("mute");
        post("setPlaybackQualityRange", [QUALITY_PREFERENCE[QUALITY_PREFERENCE.length - 1], QUALITY_PREFERENCE[0]]);
        post("setPlaybackQuality", [QUALITY_PREFERENCE[QUALITY_PREFERENCE.length - 1]]);
        if (activeRef.current) {
          tryReveal(primedRef.current ? REVEAL_RESUME_MS : REVEAL_DELAY_MS);
        } else if (!primedRef.current) {
          // Priming run: pause once HD, or at the cap.
          primeTimer = setTimeout(function check() {
            if (isHd() || performance.now() - playStartedAt > PRIME_MAX_MS) finishPrime();
            else primeTimer = setTimeout(check, 250);
          }, 400);
        } else {
          post("pauseVideo");
        }
      }
      if (state === 2 || state === 3) {
        if (state === 2) {
          playingRef.current = false;
          clearTimeout(revealTimer);
          shownRef.current = false;
          setPlaying(false);
        }
      }
      if (state === 0) setFailed(true); // ended → back to the still
      if (data.event === "onError") setFailed(true);
    };
    // Hovered while a hidden priming run is already playing: no new PLAYING
    // event will come, so reveal from here once YouTube's chrome has faded.
    revealRef.current = () => {
      if (!playingRef.current || shownRef.current) return;
      const elapsed = performance.now() - playStartedAt;
      tryReveal(Math.max(0, REVEAL_DELAY_MS - elapsed));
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
    const giveUp = setTimeout(() => {
      if (!primedRef.current && !activeRef.current) onPrimedRef.current?.();
    }, PRIME_GIVE_UP_MS);
    return () => {
      window.removeEventListener("message", onMessage);
      revealRef.current = null;
      clearInterval(hello);
      clearTimeout(revealTimer);
      clearTimeout(primeTimer);
      clearTimeout(giveUp);
      playingRef.current = false;
      shownRef.current = false;
      primedRef.current = false;
      wasActiveRef.current = false;
      setPlaying(false);
      setReady(false);
    };
  }, [mounted, tmdbId, post, reloadGen]);

  // Start / stop with the user's intent. Always muted first (browsers allow
  // muted playback); the sound toggle unmutes after.
  useEffect(() => {
    if (!mounted) return;
    if (!active) {
      // Hidden at once (is-playing needs `active`). A player that has been
      // watched or primed goes back to waiting, paused and buffered; one
      // still on its first hidden priming run keeps priming.
      if (ready && (primedRef.current || shownRef.current || wasActiveRef.current)) {
        // Silence first: if the pause is ever lost, it still can't be heard.
        post("mute");
        post("pauseVideo");
        primedRef.current = true;
      }
      return;
    }
    wasActiveRef.current = true;
    if (ready) {
      if (mutedRef.current) post("mute");
      post("playVideo");
    }
    revealRef.current?.();
    const timeout = setTimeout(() => {
      if (!shownRef.current && !playingRef.current) setFailed(true);
    }, PLAY_TIMEOUT_MS);
    return () => clearTimeout(timeout);
  }, [active, ready, mounted, post]);

  // Report only real changes: the parent passes a new callback each render,
  // and re-reporting on every render fed a render loop (React error #185).
  const onPlayingChangeRef = useRef(onPlayingChange);
  useEffect(() => {
    onPlayingChangeRef.current = onPlayingChange;
  }, [onPlayingChange]);
  useEffect(() => {
    onPlayingChangeRef.current(mounted && active && playing);
  }, [mounted, active, playing]);

  // Mute / unmute through the player API (no reload, no re-buffer). Only
  // the showing slide's player is ever unmuted.
  useEffect(() => {
    if (!mounted || !playing) return;
    post(muted || !active ? "mute" : "unMute");
  }, [muted, mounted, playing, active, post]);

  if (!mounted) return null;

  const src =
    `${YT_ORIGIN}/embed/${videoKey}?autoplay=1&mute=1&controls=0&playsinline=1` +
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
        onLoad={() => {
          // The first load is the normal start; any later one is a reload.
          loadsRef.current += 1;
          if (loadsRef.current > 1) setReloadGen((g) => g + 1);
        }}
      />
    </div>
  );
}
