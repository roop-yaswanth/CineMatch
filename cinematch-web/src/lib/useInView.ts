"use client";

import { useEffect, useState, type RefObject } from "react";

/**
 * One IntersectionObserver per rootMargin, shared by every caller. The
 * dashboard mounts hundreds of cards; one observer each would mean hundreds
 * of observers doing the same geometry work on every scroll.
 */
type Callback = (visible: boolean) => void;

const observers = new Map<string, { io: IntersectionObserver; callbacks: Map<Element, Callback> }>();

function getObserver(rootMargin: string) {
  let entry = observers.get(rootMargin);
  if (!entry) {
    const callbacks = new Map<Element, Callback>();
    const io = new IntersectionObserver(
      (records) => {
        for (const r of records) callbacks.get(r.target)?.(r.isIntersecting);
      },
      { rootMargin }
    );
    entry = { io, callbacks };
    observers.set(rootMargin, entry);
  }
  return entry;
}

/**
 * Flips to true the first time `ref` comes within `rootMargin` of the
 * viewport, then stops observing. Use it to defer per-item network work
 * (artwork lookups) until the item is about to be seen.
 *
 * Elements scrolled out of a horizontal rail are clipped by that rail, so
 * they only count once the rail itself scrolls them into view.
 * Disable observation when a parent rail owns the whole row's preloading.
 */
export function useInViewOnce(ref: RefObject<Element | null>, rootMargin = "300px", enabled = true): boolean {
  const [seen, setSeen] = useState(false);

  useEffect(() => {
    if (!enabled || seen) return;
    const el = ref.current;
    if (!el) return;
    const { io, callbacks } = getObserver(rootMargin);
    callbacks.set(el, (visible) => {
      if (!visible) return;
      callbacks.delete(el);
      io.unobserve(el);
      setSeen(true);
    });
    io.observe(el);
    return () => {
      callbacks.delete(el);
      io.unobserve(el);
    };
  }, [ref, rootMargin, seen, enabled]);

  return seen;
}
