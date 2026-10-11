"use client";

import { memo, useRef, type ReactNode } from "react";
import Link from "next/link";

import { DesktopNavTabs } from "@/components/MobileMenu";
import { IconCineMatch } from "@/components/shared/icons";
import { useHideOnScroll, useScrollProgressBar, useScrolledPast } from "@/hooks/usePageShell";

interface Props {
  onPreferences: () => void;
  onWatchlist: () => void;
  onSearch: () => void;
  accountMenu: ReactNode;
}

/**
 * Sticky dashboard header. Owns every scroll subscription itself so that
 * scrolling re-renders this bar (and only on hide/show or frosted-state
 * changes) instead of the entire dashboard tree beneath it.
 */
function DashTopbarInner({ onPreferences, onWatchlist, onSearch, accountMenu }: Props) {
  const headerHidden = useHideOnScroll(60);
  const scrolled = useScrolledPast(2);
  const progressRef = useRef<HTMLDivElement>(null);
  useScrollProgressBar(progressRef);

  return (
    <header
      className={`dash-topbar dash-topbar--floating${scrolled ? " is-scrolled" : ""}`}
      style={{ transform: headerHidden ? "translateY(-110%)" : "translateY(0)" }}
    >
      <div ref={progressRef} className="dash-topbar-progress" aria-hidden />
      <div className="dash-topbar-inner">
        <Link href="/dashboard" className="heading-display dash-brand" aria-label="CineMatch home">
          <IconCineMatch size={22} />
          <span className="dash-brand-text">CineMatch</span>
        </Link>

        <span className="desktop-only dash-topbar-nav">
          <DesktopNavTabs onPreferences={onPreferences} onWatchlist={onWatchlist} variant="capsule" />
        </span>

        <div className="dash-topbar-right">
          <button
            type="button"
            data-tour="nav-search"
            className="dash-search desktop-only"
            onClick={onSearch}
            aria-keyshortcuts="/"
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
            <span className="dash-search-text">Search movies…</span>
            <kbd className="dash-search-kbd" aria-hidden>/</kbd>
          </button>
          {accountMenu}
        </div>
      </div>
    </header>
  );
}

export const DashTopbar = memo(DashTopbarInner);
