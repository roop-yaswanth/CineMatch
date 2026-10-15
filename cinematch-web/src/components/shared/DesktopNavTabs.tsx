"use client";

import { useLayoutEffect, useRef, useState } from "react";
import { useRouter, usePathname } from "next/navigation";
import { useSession } from "@/context/SessionContext";
import {
  IconHome,
  IconCompass,
  IconBookmark,
  IconSettings,
} from "@/components/shared/icons";

interface Props {
  onPreferences?: () => void;
  onWatchlist?: () => void;
  /** Floating glass capsule with a sliding active indicator. */
  variant?: "default" | "capsule";
}

type TabKey = "dashboard" | "explore" | "watchlist" | "preferences";

/** The indicator glides with a CSS transition (compositor-driven), so a
 *  heavy page mounting mid-glide can't stall it the way a JS spring did. The
 *  easing is still a spring: globals.css `--ease-spring` is a sampled spring
 *  curve (src/lib/motion.ts), with a slight settle at the end. */
const PILL_MOVE = "var(--dur-spring) var(--ease-spring)";

/**
 * Where the pill was when the previous page's header unmounted (possibly
 * mid-glide). Every page mounts its own header, so without this the new
 * one placed the pill instantly and desktop tab switches never showed the
 * slide. The new header starts from here and finishes the glide.
 */
let handoff: { x: number; y: number; w: number; h: number; at: number } | null = null;
const HANDOFF_MAX_MS = 2000;

export function DesktopNavTabs({ onPreferences, onWatchlist, variant = "default" }: Props) {
  const router = useRouter();
  const { openPreferences, isPreferencesOpen } = useSession();
  const pathname = usePathname() ?? "/";
  const capsule = variant === "capsule";

  const isDashboardActive = pathname.startsWith("/dashboard");
  const isExploreActive = pathname.startsWith("/explore");
  const isWatchlistActive = pathname.startsWith("/your-likes");
  const isPreferencesActive = isPreferencesOpen;

  const routeKey: TabKey | null = isPreferencesActive
    ? "preferences"
    : isDashboardActive
      ? "dashboard"
      : isExploreActive
        ? "explore"
        : isWatchlistActive
          ? "watchlist"
          : null;

  // The indicator moves the instant a tab is pressed (before navigation
  // commits) so the glide is actually seen; it re-syncs with the route.
  const [pressed, setPressed] = useState<{ key: TabKey; from: TabKey | null } | null>(null);
  const indicatorKey = pressed && pressed.from === routeKey ? pressed.key : routeKey;
  const press = (key: TabKey) => setPressed({ key, from: routeKey });

  // One indicator per nav, positioned over the active tab. Every page
  // mounts its own header, so the first placement is instant (the previous
  // page already glided it there); later changes on this page animate.
  const navRef = useRef<HTMLElement>(null);
  const pillRef = useRef<HTMLSpanElement>(null);
  const placedRef = useRef(false);
  useLayoutEffect(() => {
    const nav = navRef.current;
    const pill = pillRef.current;
    if (!capsule || !nav || !pill) return;
    const place = () => {
      const tab = indicatorKey
        ? nav.querySelector<HTMLElement>(`[data-tab="${indicatorKey}"]`)
        : null;
      if (!tab) {
        pill.style.opacity = "0";
        return;
      }
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      // First placement on a freshly mounted header: continue from where
      // the last page's pill was, if that was a moment ago.
      const from = !placedRef.current && handoff && performance.now() - handoff.at < HANDOFF_MAX_MS ? handoff : null;
      handoff = null;
      if (from && !reduce) {
        pill.style.transition = "none";
        pill.style.opacity = "1";
        pill.style.width = `${from.w}px`;
        pill.style.height = `${from.h}px`;
        pill.style.transform = `translate3d(${from.x}px, ${from.y}px, 0)`;
        void pill.offsetWidth; // commit the start position before animating
        placedRef.current = true;
      }
      const animate = placedRef.current && !reduce;
      pill.style.transition = animate
        ? `transform ${PILL_MOVE}, width ${PILL_MOVE}, opacity 150ms ease`
        : "none";
      pill.style.opacity = "1";
      pill.style.width = `${tab.offsetWidth}px`;
      pill.style.height = `${tab.offsetHeight}px`;
      pill.style.transform = `translate3d(${tab.offsetLeft}px, ${tab.offsetTop}px, 0)`;
      placedRef.current = true;
    };
    place();
    // Tab widths change when web fonts load or the window resizes: re-place
    // without animating. A ResizeObserver also fires once right after
    // observe(); that call is not a resize, and handling it snapped the pill
    // mid-glide, so no switch ever animated. Only real size changes count.
    let last: number | null = null;
    const ro = new ResizeObserver(([entry]) => {
      const w = entry.contentRect.width;
      const initial = last === null;
      const same = last !== null && Math.abs(w - last) < 0.5;
      last = w;
      if (initial || same) return;
      const prev = placedRef.current;
      placedRef.current = false;
      place();
      placedRef.current = prev;
    });
    ro.observe(nav);
    return () => ro.disconnect();
  }, [capsule, indicatorKey]);

  // Leaving the page: remember the pill's live position for the next header.
  useLayoutEffect(() => {
    const pill = pillRef.current;
    return () => {
      if (!pill || pill.style.opacity === "0") return;
      const m = new DOMMatrixReadOnly(getComputedStyle(pill).transform);
      const r = pill.getBoundingClientRect();
      if (!r.width) return;
      handoff = { x: m.m41, y: m.m42, w: r.width, h: r.height, at: performance.now() };
    };
  }, []);

  return (
    <nav
      ref={navRef}
      className={`desktop-center-nav${capsule ? " nav-capsule" : ""}`}
      aria-label="Primary Navigation"
    >
      {capsule && <span ref={pillRef} className="nav-capsule-indicator" aria-hidden="true" />}
      <button
        type="button"
        data-tour="nav-dashboard"
        data-tab="dashboard"
        className={`desktop-center-tab ${isDashboardActive ? "active" : ""}`}
        onClick={() => { press("dashboard"); router.push("/dashboard"); }}
        aria-current={isDashboardActive ? "page" : undefined}
      >
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconHome size={14} />
        </span>
        <span>Dashboard</span>
      </button>

      <button
        type="button"
        data-tour="nav-explore"
        data-tab="explore"
        className={`desktop-center-tab ${isExploreActive ? "active" : ""}`}
        onClick={() => { press("explore"); router.push("/explore"); }}
        aria-current={isExploreActive ? "page" : undefined}
      >
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconCompass size={14} />
        </span>
        <span>Explore</span>
      </button>

      <button
        type="button"
        data-tour="nav-watchlist"
        data-tab="watchlist"
        className={`desktop-center-tab ${isWatchlistActive ? "active" : ""}`}
        onClick={() => {
          press("watchlist");
          if (onWatchlist) onWatchlist();
          else router.push("/your-likes?filter=watchlist");
        }}
        aria-current={isWatchlistActive ? "page" : undefined}
      >
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconBookmark size={14} />
        </span>
        <span>Watchlist</span>
      </button>

      <button
        type="button"
        data-tour="nav-preferences"
        data-tab="preferences"
        className={`desktop-center-tab ${isPreferencesActive ? "active" : ""}`}
        onClick={() => {
          if (onPreferences) onPreferences();
          else openPreferences();
        }}
      >
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconSettings size={14} />
        </span>
        <span>Preferences</span>
      </button>
    </nav>
  );
}
