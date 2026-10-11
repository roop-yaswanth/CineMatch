"use client";

import { useCallback } from "react";

/**
 * Marks a horizontal scroller with `data-fade-start` / `data-fade-end` while
 * content is hidden past that edge, so CSS can fade only the edge(s) that
 * actually have more to scroll — an affordance that the row scrolls,
 * without fading the last item once the user reaches it.
 *
 * Returns a callback ref (React 19 ref cleanup), so it attaches whenever the
 * element mounts — including after a loading state — not just on first render.
 */
export function useEdgeFade() {
  return useCallback((el: HTMLElement | null) => {
    if (!el) return;
    let raf = 0;
    const update = () => {
      raf = 0;
      const max = el.scrollWidth - el.clientWidth;
      el.toggleAttribute("data-fade-start", el.scrollLeft > 4);
      el.toggleAttribute("data-fade-end", max > 4 && el.scrollLeft < max - 4);
    };
    const schedule = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };
    update();
    el.addEventListener("scroll", schedule, { passive: true });
    const ro = new ResizeObserver(schedule);
    ro.observe(el);
    for (const child of Array.from(el.children)) ro.observe(child);
    return () => {
      el.removeEventListener("scroll", schedule);
      ro.disconnect();
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);
}
