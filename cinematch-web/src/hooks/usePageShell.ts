"use client";

import { useEffect, useState, useCallback, type RefObject } from "react";

/**
 * Drives a scroll-depth bar by writing `transform` straight to the element.
 * This used to be React state, which re-rendered the whole dashboard (every
 * shelf, every card) on each animation frame while scrolling.
 */
export function useScrollProgressBar(barRef: RefObject<HTMLElement | null>) {
  useEffect(() => {
    let raf = 0;
    const update = () => {
      raf = 0;
      const el = barRef.current;
      if (!el) return;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const p = max > 40 ? Math.min(window.scrollY / max, 1) : 0;
      el.style.transform = `scaleX(${p})`;
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [barRef]);
}

/** True once the page is scrolled past `offset` px. Re-renders only on crossing. */
export function useScrolledPast(offset = 2) {
  const [past, setPast] = useState(false);
  useEffect(() => {
    let raf = 0;
    const update = () => {
      raf = 0;
      setPast(window.scrollY > offset);
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, [offset]);
  return past;
}

export function useDebouncedValue<T>(value: T, delay = 200) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(t);
  }, [value, delay]);
  return debounced;
}

export function useLocalStorageFlag(key: string) {
  const get = useCallback(() => {
    try { return sessionStorage.getItem(key) === "1"; } catch { return false; }
  }, [key]);
  const set = useCallback((v: boolean) => {
    try { if (v) sessionStorage.setItem(key, "1"); else sessionStorage.removeItem(key); } catch { }
  }, [key]);
  const clear = useCallback(() => { try { sessionStorage.removeItem(key); } catch { } }, [key]);
  return { get, set, clear };
}
