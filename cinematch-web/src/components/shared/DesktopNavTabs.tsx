"use client";

import { useState } from "react";
import { useRouter, usePathname } from "next/navigation";
import { motion, useReducedMotion } from "framer-motion";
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

/** Spring for the sliding indicator: quick, with a hint of settle. */
const PILL_SPRING = { type: "spring", stiffness: 520, damping: 40, mass: 0.9 } as const;

export function DesktopNavTabs({ onPreferences, onWatchlist, variant = "default" }: Props) {
  const router = useRouter();
  const { openPreferences, isPreferencesOpen } = useSession();
  const pathname = usePathname() ?? "/";
  const reduceMotion = useReducedMotion();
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

  const pill = (key: TabKey) =>
    capsule && indicatorKey === key ? (
      <motion.span
        layoutId="nav-capsule-indicator"
        className="nav-capsule-indicator"
        transition={reduceMotion ? { duration: 0 } : PILL_SPRING}
        aria-hidden="true"
      />
    ) : null;

  return (
    <nav className={`desktop-center-nav${capsule ? " nav-capsule" : ""}`} aria-label="Primary Navigation">
      <button
        type="button"
        data-tour="nav-dashboard"
        className={`desktop-center-tab ${isDashboardActive ? "active" : ""}`}
        onClick={() => { press("dashboard"); router.push("/dashboard"); }}
        aria-current={isDashboardActive ? "page" : undefined}
      >
        {pill("dashboard")}
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconHome size={14} />
        </span>
        <span>Dashboard</span>
      </button>

      <button
        type="button"
        data-tour="nav-explore"
        className={`desktop-center-tab ${isExploreActive ? "active" : ""}`}
        onClick={() => { press("explore"); router.push("/explore"); }}
        aria-current={isExploreActive ? "page" : undefined}
      >
        {pill("explore")}
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconCompass size={14} />
        </span>
        <span>Explore</span>
      </button>

      <button
        type="button"
        data-tour="nav-watchlist"
        className={`desktop-center-tab ${isWatchlistActive ? "active" : ""}`}
        onClick={() => {
          press("watchlist");
          if (onWatchlist) onWatchlist();
          else router.push("/your-likes?filter=watchlist");
        }}
        aria-current={isWatchlistActive ? "page" : undefined}
      >
        {pill("watchlist")}
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconBookmark size={14} />
        </span>
        <span>Watchlist</span>
      </button>

      <button
        type="button"
        data-tour="nav-preferences"
        className={`desktop-center-tab ${isPreferencesActive ? "active" : ""}`}
        onClick={() => {
          if (onPreferences) onPreferences();
          else openPreferences();
        }}
      >
        {pill("preferences")}
        <span className="desktop-tab-icon" aria-hidden="true">
          <IconSettings size={14} />
        </span>
        <span>Preferences</span>
      </button>
    </nav>
  );
}
