"use client";

/**
 * AppBottomNav — Mobile tab bar (hidden on desktop ≥900px).
 * Icons come from the shared SSOT (@/components/shared/icons) — never define them locally.
 */

import Link from "next/link";
import { usePathname, useSearchParams, useRouter } from "next/navigation";
import { useEffect, useRef, useState, useCallback } from "react";

import { useMounted } from "@/lib/useMounted";
import { useVisualViewportPin } from "@/lib/useVisualViewportPin";
import { useSession } from "@/context/SessionContext";
import {
  IconHome,
  IconCompass,
  IconBookmark,
  IconHeart,
  IconSearch,
} from "@/components/shared/icons";

interface NavItem {
  href: string;
  label: string;
  id: "home" | "explore" | "watchlist" | "likes" | "search";
  Icon: React.FC<{ active: boolean; size?: number }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: "home", href: "/dashboard", label: "Home", Icon: IconHome },
  { id: "explore", href: "/explore", label: "Explore", Icon: IconCompass },
  { id: "watchlist", href: "/your-likes?filter=watchlist", label: "Watchlist", Icon: IconBookmark },
  { id: "likes", href: "/your-likes?filter=love", label: "Likes", Icon: IconHeart },
  { id: "search", href: "/search", label: "Search", Icon: IconSearch },
];

const HIDDEN_ROUTES: Array<(p: string) => boolean> = [
  (p) => p === "/" || p === "",
  (p) => p === "/login" || p.startsWith("/login/"),
  (p) => p.startsWith("/onboarding"),
  (p) => p.startsWith("/about") || p.startsWith("/terms") || p.startsWith("/privacy"),
];

function activeIdFor(pathname: string, filterParam: string | null): NavItem["id"] | null {
  if (pathname === "/dashboard") return "home";
  if (pathname.startsWith("/explore")) return "explore";
  if (pathname.startsWith("/search")) return "search";
  if (pathname.startsWith("/your-likes")) {
    return filterParam === "watchlist" ? "watchlist" : "likes";
  }
  return null;
}

export default function AppBottomNav() {
  const router = useRouter();
  const { session } = useSession();
  const pathname = usePathname() ?? "/";
  const searchParams = useSearchParams();
  const filterParam = searchParams?.get("filter") ?? null;
  const [optimisticId, setOptimisticId] = useState<NavItem["id"] | null>(null);

  const mounted = useMounted();
  const containerRef = useRef<HTMLElement>(null);
  // Stay on the visible bottom edge while the page is pinch-zoomed.
  const pinRef = useVisualViewportPin<HTMLDivElement>();
  const startPosRef = useRef<{ x: number; y: number } | null>(null);
  const isDraggingRef = useRef(false);
  const justDraggedRef = useRef(false);
  const [isDragging, setIsDragging] = useState(false);

  const activeId = activeIdFor(pathname, filterParam);
  const displayedActiveId = (optimisticId && optimisticId !== activeId) ? optimisticId : activeId;
  const activeIndex = Math.max(0, NAV_ITEMS.findIndex((item) => item.id === displayedActiveId));

  // The bubble glides with a CSS transition, which the compositor runs even
  // while the next page is mounting (a JS spring froze mid-way there, so
  // Watchlist → Home looked like it stuck and then jumped). While a finger
  // scrubs, it follows directly with no transition. The easing is a sampled
  // spring curve (globals.css --ease-spring), so it still lands like one.
  const bubbleRef = useRef<HTMLDivElement>(null);
  const moveBubble = useCallback((pos: number, animate: boolean) => {
    const el = bubbleRef.current;
    if (!el) return;
    el.style.transition = animate ? "transform var(--dur-spring) var(--ease-spring)" : "none";
    el.style.transform = `translate3d(${pos * 100}%, 0, 0)`;
  }, []);

  const [scrubIndex, setScrubIndex] = useState<number>(activeIndex);

  useEffect(() => {
    if (!isDraggingRef.current) {
      moveBubble(activeIndex, true);
      setScrubIndex(activeIndex);
    }
  }, [activeIndex, moveBubble]);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setOptimisticId(null);
  }, [pathname, filterParam]);

  const calculateTargetFromX = useCallback((clientX: number) => {
    if (!containerRef.current) return { fractional: 0, targetIndex: 0 };
    const rect = containerRef.current.getBoundingClientRect();
    const paddingLeft = 6;
    const paddingRight = 6;
    const usableWidth = rect.width - (paddingLeft + paddingRight);
    if (usableWidth <= 0) return { fractional: 0, targetIndex: 0 };
    const itemWidth = usableWidth / NAV_ITEMS.length;
    const relativeX = clientX - rect.left - paddingLeft;
    const centerAligned = (relativeX / itemWidth) - 0.5;
    const fractional = Math.max(0, Math.min(NAV_ITEMS.length - 1, centerAligned));
    const targetIndex = Math.max(0, Math.min(NAV_ITEMS.length - 1, Math.floor(relativeX / itemWidth)));
    return { fractional, targetIndex };
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLElement>) => {
    if (e.button !== 0) return;
    startPosRef.current = { x: e.clientX, y: e.clientY };
    isDraggingRef.current = false;
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (!startPosRef.current) return;
    const dx = e.clientX - startPosRef.current.x;
    const dy = e.clientY - startPosRef.current.y;

    if (!isDraggingRef.current) {
      // Require an intentional horizontal drag (>12px) before starting scrub
      if (Math.abs(dx) > 12 && Math.abs(dx) > Math.abs(dy)) {
        isDraggingRef.current = true;
        setIsDragging(true);
        try {
          containerRef.current?.setPointerCapture(e.pointerId);
        } catch { }
      } else {
        return;
      }
    }

    const { fractional, targetIndex } = calculateTargetFromX(e.clientX);
    moveBubble(fractional, false);
    if (targetIndex !== scrubIndex) {
      setScrubIndex(targetIndex);
      if (typeof navigator !== "undefined" && navigator.vibrate) {
        try { navigator.vibrate(5); } catch { }
      }
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLElement>) => {
    const wasDragging = isDraggingRef.current;
    startPosRef.current = null;
    isDraggingRef.current = false;
    setIsDragging(false);

    if (wasDragging) {
      justDraggedRef.current = true;
      setTimeout(() => {
        justDraggedRef.current = false;
      }, 150);

      try {
        containerRef.current?.releasePointerCapture(e.pointerId);
      } catch { }

      const { targetIndex } = calculateTargetFromX(e.clientX);
      moveBubble(targetIndex, true);
      setScrubIndex(targetIndex);

      const targetItem = NAV_ITEMS[targetIndex];
      if (targetItem && displayedActiveId !== targetItem.id) {
        setOptimisticId(targetItem.id);
        const currentIsYourLikes = pathname.startsWith("/your-likes");
        const targetIsYourLikes = targetItem.href.startsWith("/your-likes");

        if (currentIsYourLikes && targetIsYourLikes) {
          const targetFilter = targetItem.id === "watchlist" ? "watchlist" : "love";
          if (typeof window !== "undefined") {
            window.dispatchEvent(new CustomEvent("cinematch:filter-change", { detail: targetFilter }));
          }
          router.replace(targetItem.href, { scroll: false });
        } else {
          router.push(targetItem.href);
        }
      }
    }
  };

  const handlePointerCancel = () => {
    startPosRef.current = null;
    if (isDraggingRef.current) {
      isDraggingRef.current = false;
      setIsDragging(false);
      moveBubble(activeIndex, true);
      setScrubIndex(activeIndex);
    }
  };

  if (!mounted || !session) return null;
  if (HIDDEN_ROUTES.some((m) => m(pathname))) return null;

  return (
    <div
      ref={pinRef}
      className="app-bottom-nav"
      style={{
        position: "fixed",
        left: 0,
        right: 0,
        bottom: 0,
        zIndex: 80,
        display: "flex",
        justifyContent: "center",
        alignItems: "center",
        padding: "0 clamp(8px, 2.5vw, 16px) calc(14px + env(safe-area-inset-bottom, 0px))",
        pointerEvents: "auto",
      }}
    >
      <nav
        ref={containerRef}
        aria-label="Primary navigation"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerCancel}
        style={{
          position: "relative",
          display: "grid",
          gridTemplateColumns: "repeat(5, 1fr)",
          alignItems: "center",
          width: "100%",
          maxWidth: "430px",
          minWidth: "320px",
          padding: "5px 6px",
          borderRadius: "999px",
          // Near-opaque, so no backdrop blur: a blur on a fixed bar is
          // recomputed every scrolled frame, which stutters on mid-range phones.
          background: "rgba(18, 19, 24, 0.97)",
          border: "1px solid rgba(255, 255, 255, 0.12)",
          boxShadow: "0 16px 36px rgba(0, 0, 0, 0.65), 0 2px 8px rgba(0, 0, 0, 0.4), 0 1px 0 rgba(255, 255, 255, 0.12) inset",
          touchAction: "none",
          userSelect: "none",
          WebkitUserSelect: "none",
          cursor: "pointer",
        }}
      >
        <div
          ref={bubbleRef}
          aria-hidden
          style={{
            position: "absolute",
            top: "5px",
            bottom: "5px",
            left: "6px",
            width: "calc((100% - 12px) / 5)",
            transform: `translate3d(${activeIndex * 100}%, 0, 0)`,
            borderRadius: "999px",
            background: "linear-gradient(180deg, rgba(255, 255, 255, 0.16) 0%, rgba(255, 255, 255, 0.07) 100%)",
            border: "1px solid rgba(255, 255, 255, 0.18)",
            boxShadow: "0 2px 8px rgba(0, 0, 0, 0.35)",
            pointerEvents: "none",
            zIndex: 0,
            willChange: "transform",
          }}
        />

        {NAV_ITEMS.map((item, idx) => {
          const isActive = isDragging ? scrubIndex === idx : displayedActiveId === item.id;
          return (
            <Link
              key={item.id}
              data-tour={`bottom-${item.id}`}
              href={item.href}
              prefetch={false}
              onClick={(e) => {
                if (justDraggedRef.current) {
                  e.preventDefault();
                  return;
                }

                if (displayedActiveId === item.id) {
                  e.preventDefault();
                  if (typeof window !== "undefined") {
                    window.scrollTo({ top: 0, behavior: "smooth" });
                  }
                  return;
                }

                setOptimisticId(item.id);
                moveBubble(idx, true);
                setScrubIndex(idx);

                const currentIsYourLikes = pathname.startsWith("/your-likes");
                const targetIsYourLikes = item.href.startsWith("/your-likes");

                if (currentIsYourLikes && targetIsYourLikes) {
                  e.preventDefault();
                  const targetFilter = item.id === "watchlist" ? "watchlist" : "love";
                  if (typeof window !== "undefined") {
                    window.dispatchEvent(new CustomEvent("cinematch:filter-change", { detail: targetFilter }));
                  }
                  router.replace(item.href, { scroll: false });
                  return;
                }
              }}
              aria-current={isActive ? "page" : undefined}
              aria-label={item.label}
              style={{
                position: "relative",
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: "2px",
                minWidth: 0,
                minHeight: "48px",
                padding: "6px 2px",
                borderRadius: "999px",
                textDecoration: "none",
                color: isActive ? "#ffffff" : "rgba(255, 255, 255, 0.65)",
                transition: "color 180ms ease",
                cursor: "pointer",
                zIndex: 1,
                overflow: "hidden",
              }}
            >
              <span
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  height: "22px",
                  transform: isActive ? "scale(1.06)" : "scale(1)",
                  transition: "transform var(--dur-spring) var(--ease-spring)",
                }}
              >
                <item.Icon active={isActive} size={20} />
              </span>
              <span
                style={{
                  fontSize: "10px",
                  fontWeight: isActive ? 600 : 500,
                  letterSpacing: "-0.01em",
                  lineHeight: 1.15,
                  color: isActive ? "#ffffff" : "rgba(255, 255, 255, 0.55)",
                  transition: "color 180ms ease, font-weight 180ms ease",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                  maxWidth: "100%",
                  textAlign: "center",
                  display: "block",
                }}
              >
                {item.label}
              </span>
            </Link>
          );
        })}
      </nav>

      <style>{`
        @media (min-width: 900px) {
          .app-bottom-nav { display: none !important; }
        }
      `}</style>
    </div>
  );
}
